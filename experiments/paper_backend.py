"""All-six LDA/PLDA runner generalized from the recorded ECAPA/FBank pilot.
Original scoring, covariance routines, selection grid and output format retained.
"""
from pathlib import Path
import json
from collections import Counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import bao_sitw_audit as a
import bao_sitw_combinations as b
from bao_sitw_next import EPOCHS


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def paths(root, slug, feat):
    root=Path(root)
    if slug=='ecapa':
        c=root/'exp'/'speaker50_wide384_finetune_afsc_duration'/'cache'
        f=root/a.ECAPA/'cache'/a.MODE
        return c/f'{feat}_train_embeddings.npz',c/f'{feat}_eval_embeddings.npz',f/f'pretrained_{feat}_all_dev_embeddings.npz',f/f'pretrained_{feat}_sitw_eval_{a.MODE}.npz'
    c=root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/'cache'
    f=root/a.OTHER/slug/'cache'
    return c/f'{feat}_train_fixed_30s_end_aligned_chunk_mean.npz',c/f'{feat}_eval_fixed_30s_end_aligned_chunk_mean.npz',f/f'{feat}_dev_fixed_30s_chunk_mean.npz',f/f'{feat}_eval_fixed_30s_chunk_mean.npz'


def score_paths(root, slug, feat):
    root=Path(root)
    if slug=='ecapa':
        p=root/a.ECAPA/'results'/a.MODE
        return [p/'pre_finetuning'/feat/'test_1_pre_scores.npz',p/'post_finetuning'/feat/'test_2_post_scores.npz']
    return [root/a.OTHER/slug/'results'/feat/'official_eval_scores.npz']


def dev_score_path(root,slug,feat):
    root=Path(root)
    if slug=='ecapa':
        return root/'exp'/'speaker50_wide384_finetune_afsc_duration'/f'{feat}_wide384_drop040'/'wide_h384_drop040'/'seed_1234'/'scores_all_epochs.npz'
    return root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/feat/'adapter_once_10_epochs'/'scores_all_epochs.npz'


def inventory(root):
    rows=[]
    for enc,feat,slug in b.CONDITIONS:
        files=list(zip(('Dev train','Dev validation','Dev all','Eval'),paths(root,slug,feat)))
        files += [('Official scores',p) for p in score_paths(root,slug,feat)]
        files += [('Dev SupCon trajectory (preferred)',dev_score_path(root,slug,feat))]
        rows.extend(dict(encoder=enc,feature=feat,role=k,exists=p.is_file(),path=str(p)) for k,p in files)
    return pd.DataFrame(rows)


def load(root,slug,feat,dev_only=False):
    pt,pv,pa,pe=paths(root,slug,feat)
    xt,yt,it=a.load_dev_cache(pt); xv,yv,iv=a.load_dev_cache(pv)
    if slug=='ecapa':
        xa,ya,ia=a.load_dev_cache(pa)
        lookup=dict(zip(ia,ya))
        require(all(lookup.get(u)==s for u,s in zip(np.r_[it,iv],np.r_[yt,yv])),'Dev IDs mismatch')
    else:
        with np.load(pa,allow_pickle=True) as f:
            xa=f['embeddings'].astype(np.float64); ya=f['labels_or_ids'].astype(str)
    require((xt.shape,xv.shape,xa.shape)==((992,192),(354,192),(1958,192)),f'Dev counts {slug}/{feat}')
    require((len(set(yt)),len(set(yv)),len(set(ya)))==(60,59,119) and not set(yt)&set(yv) and set(ya)==set(yt)|set(yv),'Dev split mismatch')
    require(all(np.isfinite(x).all() for x in (xt,xv,xa)),'Nonfinite embeddings')
    vi,vj,vy=a.controlled_pairs(yv)
    require(len(vy)==7756 and int(vy.sum())==885,'Dev trial counts mismatch')
    return dict(xt=xt,yt=yt,it=it,xv=xv,yv=yv,iv=iv,xa=xa,ya=ya,vi=vi,vj=vj,vy=vy,pe=pe)


def eval_data(d,slug):
    with np.load(d['pe'],allow_pickle=(slug!='ecapa')) as f:
        xe=f['embs' if slug=='ecapa' else 'embeddings'].astype(np.float64)
        ids=f['utt_ids' if slug=='ecapa' else 'labels_or_ids'].astype(str)
    require(xe.shape==(2883,192) and len(set(ids))==2883 and np.isfinite(xe).all(),'Eval cache mismatch')
    return xe,ids


def fit_all(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inv=inventory(root);inv.to_csv(out/'input_inventory.csv',index=False)
    missing=inv[~inv.exists & ~inv.role.str.contains('preferred')]
    require(missing.empty,'Missing required inputs; see input_inventory.csv:\n'+missing.to_string(index=False))
    ref=load(root,'ecapa','fbank'); results=[]
    # Read the official keys directly; baseline score identity checks fix the trial order.
    trials,stat,_=a.eval_trials(root,out)
    (out/'eval_protocol.json').write_text(json.dumps(stat,indent=2))
    y=trials.label.to_numpy()
    with threadpool_limits(limits=2):
        for enc,feat,slug in b.CONDITIONS:
            d=load(root,slug,feat)
            require(dict(zip(d['it'],d['yt']))==dict(zip(ref['it'],ref['yt'])) and dict(zip(d['iv'],d['yv']))==dict(zip(ref['iv'],ref['yv'])) and Counter(d['ya'])==Counter(ref['ya']),'Dev split differs across systems')
            stem=f'{slug}_{feat}_backend'; pilot=(slug,feat)==('ecapa','fbank')
            selpath=out/('backend_selected.json' if pilot else stem+'_selected.json')
            gridpath=out/('backend_dev_selection.csv' if pilot else stem+'_selection.csv')
            modelpath=out/(stem+'_models.npz');scorepath=out/(stem+'_scores.npz');tablepath=out/(stem+'_eval.csv')
            xt,yt,xv,xa,ya,vi,vj,vy=(d[k] for k in ('xt','yt','xv','xa','ya','vi','vj','vy'))
            # Always validate inputs and saved baseline before reusing an existing fit.
            xe,ids=eval_data(d,slug);idx={u:k for k,u in enumerate(ids)}
            i=np.array([idx[u] for u in trials.enroll_utt]);j=np.array([idx[u] for u in trials.test_utt])
            yy,old,_=a.read_scores(root,enc,feat)
            require(np.array_equal(y,yy) and np.allclose(a.cosine(xe,i,j),old[0],atol=2e-6,rtol=0),'Official trial/baseline mismatch')
            if all(p.is_file() for p in (selpath,gridpath,modelpath,scorepath,tablepath)):
                with np.load(scorepath,allow_pickle=False) as f:
                    require(np.array_equal(f['labels'],y) and np.array_equal(f['utt_ids'][f['enroll_idx']],ids[i]) and np.array_equal(f['utt_ids'][f['test_idx']],ids[j]),'Saved backend trial order mismatch')
                    ls,ps=f['lda_scores'],f['plda_scores']
                # Verify saved model against current train/eval embeddings before resuming.
                best=json.loads(selpath.read_text())
                mu,w=a.fit_lda(xa,ya,best['LDA']['reg'])
                p=a.plda_fit(xa,ya,best['PLDA']['dim'],best['PLDA']['reg'],iters=30)
                require(np.allclose(a.cosine((xe-mu)@w,i,j),ls,atol=2e-6,rtol=0) and np.allclose(a.plda_score(p,xe,i,j),ps,atol=2e-5,rtol=1e-6),'Saved statistical scores differ from current data')
            else:
                rows=[]
                for reg in (.001,.01,.05,.1,.25,.5):
                    mu,w=a.fit_lda(xt,yt,reg); rows.append(dict(method='LDA',dim=192,reg=reg,**a.metrics(a.cosine((xv-mu)@w,vi,vj),vy)))
                for dim,reg in b.GRID:
                    p=a.plda_fit(xt,yt,dim,reg,iters=30); rows.append(dict(method='PLDA',dim=dim,reg=reg,**a.metrics(a.plda_score(p,xv,vi,vj),vy)))
                t=pd.DataFrame(rows);t.to_csv(gridpath,index=False);best={}
                for method in ('LDA','PLDA'):
                    r=t[t.method==method].sort_values(['eer_pct','minDCF','dim','reg']).iloc[0]
                    best[method]=dict(dim=int(r.dim),reg=float(r.reg),dev_eer_pct=float(r.eer_pct),dev_minDCF=float(r.minDCF))
                selpath.write_text(json.dumps(best,indent=2))
                mu,w=a.fit_lda(xa,ya,best['LDA']['reg']);ls=a.cosine((xe-mu)@w,i,j)
                p=a.plda_fit(xa,ya,best['PLDA']['dim'],best['PLDA']['reg'],iters=30);ps=a.plda_score(p,xe,i,j)
                np.savez_compressed(modelpath,lda_mu=mu,lda_w=w,**{'plda_'+k:v for k,v in p.items()})
                np.savez_compressed(scorepath,labels=y,lda_scores=ls,plda_scores=ps,utt_ids=ids,enroll_idx=i,test_idx=j)
            r=pd.DataFrame([dict(method=k,**a.metrics(s,y)) for k,s in zip(a.METHODS+('LDA','PLDA'),old+[ls,ps])]);r.to_csv(tablepath,index=False)
            results.append(r.assign(encoder=enc,feature=feat));print(enc,feat,'\n',r.to_string(index=False),flush=True)
    ans=pd.concat(results,ignore_index=True)[['encoder','feature','method','eer_pct','minDCF']]
    ans.to_csv(out/'all6_backend_eval.csv',index=False)
    return ans
