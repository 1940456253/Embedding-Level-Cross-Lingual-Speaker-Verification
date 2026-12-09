"""Windows-friendly entry point: cached embeddings -> independent scores -> paper experiments."""
from pathlib import Path
import argparse, sys, shutil, hashlib, json
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'experiments'))
import numpy as np
# Compatibility for trusted NumPy 2.x object-array caches on NumPy 1.x.
if int(np.__version__.split('.')[0]) < 2:
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric
    sys.modules.setdefault('numpy._core', numpy.core)
    sys.modules.setdefault('numpy._core.multiarray', numpy.core.multiarray)
    sys.modules.setdefault('numpy._core.numeric', numpy.core.numeric)
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import bao_sitw_audit as audit
import bao_sitw_combinations as base
import paper_backend as backend
from bao_sitw_next import EPOCHS


def copy_verified(src, dst):
    if not src.is_file(): raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(dst.read_bytes()).digest():
            raise RuntimeError(f'Existing file differs: {dst}; use a fresh work directory')
    else: shutil.copy2(src, dst)


def prepare(emb, protocol, work):
    if not (emb/'01_MFCC_FBank').is_dir() and (emb/'SITW_Embeddings_v2'/'01_MFCC_FBank').is_dir():
        emb=emb/'SITW_Embeddings_v2'
    for enc, feat, slug in base.CONDITIONS:
        feature={'mfcc':'MFCC','fbank':'FBank'}[feat]
        for role, dst in zip(('Dev_Train','Dev_Validation','Dev_All','Eval'),backend.paths(work,slug,feat)):
            copy_verified(emb/'01_MFCC_FBank'/enc/feature/f'{enc}_{feature}_{role}.npz',dst)
    for name, folder in [('enroll-core.lst','lists'),('trial-core-core.lst','lists'),('core-core.lst','keys')]:
        candidates=[protocol/folder/name,protocol/name,protocol/'eval'/folder/name]
        src=next((p for p in candidates if p.is_file()),None)
        if src is None: raise FileNotFoundError(f'Missing official {name} under {protocol}')
        copy_verified(src,work/'eval'/folder/name)
    keys=audit.protocol_rows((work/'eval/keys/core-core.lst').read_text(encoding='utf-8-sig'),3)
    trials=audit.protocol_rows((work/'eval/lists/trial-core-core.lst').read_text(encoding='utf-8-sig'),2)
    key_pairs=[tuple(x[:2]) for x in keys]; trial_pairs=[tuple(x) for x in trials]
    if key_pairs != trial_pairs:
        from collections import Counter
        if Counter(key_pairs)!=Counter(trial_pairs):
            raise RuntimeError('Official trial and key pairs differ; inspect source lists.')
        print('Trial order differs from key order; using teacher key order.',flush=True)


def calculate(work,out,device,baseline_only):
    out.mkdir(parents=True,exist_ok=True)
    trials,stat,_=audit.eval_trials(work,out)
    (out/'eval_protocol.json').write_text(json.dumps(stat,indent=2),encoding='utf-8')
    y=trials.label.to_numpy(); rows=[]
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for enc,feat,slug in base.CONDITIONS:
            print(f'\n{enc} {feat}',flush=True)
            d=backend.load(work,slug,feat); xe,ids=backend.eval_data(d,slug)
            idx={u:k for k,u in enumerate(ids)}
            i=np.array([idx[u] for u in trials.enroll_utt]); j=np.array([idx[u] for u in trials.test_utt])
            baseline=audit.cosine(xe,i,j).astype(np.float32)
            xa=d['xa'].astype(np.float32); xf=xe.astype(np.float32)
            z=audit.cosine((xf-xa.mean(0))/np.maximum(xa.std(0),1e-5),i,j).astype(np.float32)
            scores={'baseline':baseline,'zscore':z}
            if not baseline_only:
                epochs=EPOCHS[slug,feat]
                model,h=base.train(xa,d['ya'],epochs,1234,device,callback=lambda ep,m,s: print('final adapter',ep,s,flush=True))
                adapted=base.transform(model,base.l2(xe)); ad=audit.cosine(adapted,i,j).astype(np.float32); fusion=.5*z+.5*ad
                scores.update(adapter=ad,fusion=fusion)
                stem=f'{slug}_{feat}'
                torch.save(base.model_state(model),out/f'{stem}_final_adapter.pt')
                pd.DataFrame(h).to_csv(out/f'{stem}_adapter_training.csv',index=False)
                paths=backend.score_paths(work,slug,feat)
                for p in paths:p.parent.mkdir(parents=True,exist_ok=True)
                if slug=='ecapa':
                    np.savez_compressed(paths[0],labels=y,utt_ids=ids,baseline_scores=baseline,zscore_scores=z)
                    np.savez_compressed(paths[1],labels=y,utt_ids=ids,zscore_scores=z,adapter_scores=ad,fusion_scores=fusion)
                else:
                    np.savez_compressed(paths[0],labels=y,utt_ids=ids,baseline_scores=baseline,pretrained_zscore_scores=z,selected_zscore_scores=z,adapter_scores=ad,fusion_scores=fusion)
            for k,s in scores.items():
                m=audit.metrics(s,y)
                rows.append(dict(encoder=enc,feature=feat,method=k,**m))
                print(rows[-1],flush=True)
            pd.DataFrame(rows).to_csv(out/'independent_scores_metrics.csv',index=False)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embeddings',type=Path,default=Path(r'D:\SITW_Embeddings_v2'))
    p.add_argument('--protocol',type=Path,default=Path(r'D:\eval'))
    p.add_argument('--work',type=Path,default=Path(r'D:\SITW_WORK_v2'))
    p.add_argument('--out',type=Path,default=HERE/'results'/'run_v2')
    p.add_argument('--device',default='auto',choices=['auto','cuda','cpu'])
    p.add_argument('--stage',choices=['check','baseline','scores','paper'],default='baseline')
    p.add_argument('--experiments',type=int,nargs='+',choices=range(1,8),default=list(range(1,8)))
    a=p.parse_args(); work=a.work.resolve(); out=a.out.resolve()
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    prepare(a.embeddings,a.protocol,work)
    print('Device:',device,'Work:',work,'Output:',out,flush=True)
    if a.stage=='check':
        for enc,feat,slug in base.CONDITIONS:
            d=backend.load(work,slug,feat); backend.eval_data(d,slug); print('OK',enc,feat)
        return
    if a.stage=='baseline':
        calculate(work,out/'baseline',device,True)
    else:
        marker=out/'generated_scores_config.json'
        cfg={'work':str(work),'device':str(device),'torch':torch.__version__,'algorithm':'teacher_supcon_retrain_v1','seed':1234}
        if marker.is_file():
            if json.loads(marker.read_text())!=cfg: raise RuntimeError('Scores configuration changed; choose fresh --work and --out.')
            for enc,feat,slug in base.CONDITIONS:
                audit.read_scores(work,enc,feat)
            print('Using scores independently generated by this run.',flush=True)
        else:
            if (out/'paper').exists(): raise RuntimeError('Existing paper results without score provenance; choose fresh --out.')
            if any(p.exists() for enc,feat,slug in base.CONDITIONS for p in backend.score_paths(work,slug,feat)):
                raise RuntimeError('Existing score caches without matching run provenance; choose fresh --work and --out.')
            calculate(work,out,device,False)
            marker.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    if a.stage=='paper':
        from run_paper import PaperExperiments
        runner=PaperExperiments(work,out/'paper',str(device)); runner.run(a.experiments); print(runner.export())

if __name__=='__main__': main()
