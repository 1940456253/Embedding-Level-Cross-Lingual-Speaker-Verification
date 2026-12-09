# Experiment R: replace the contrastive adapter score by the original score.
# Run after G-P in the existing notebook; no new upload, no training.
from pathlib import Path
import json, zipfile, traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

R_INCLUDE_FEW = True  # False: run the six 119-speaker conditions only.


def run_R(n, include_few=True):
    a, b = n.a, n.b
    src = n.out / 'combinations_v3'
    dest = n.out / 'combinations_v5_baseline_control'
    dest.mkdir(parents=True, exist_ok=True)
    pairs = [
        ('LDA_raw50', 'LDA_Adapter_raw50'),
        ('LDA_z50', 'LDA_Adapter_z50'),
        ('PLDA_z50', 'PLDA_Adapter_z50'),
        ('LDA_PLDA_z_equal', 'LDA_Adapter_PLDA_z_equal'),
    ]

    def check(ok, msg):
        if not ok:
            raise RuntimeError(msg)

    def load_npz(path):
        with np.load(path, allow_pickle=False) as f:
            return {k:f[k] for k in f.files}

    def fit_scale(s):
        s = np.asarray(s, dtype=np.float64)
        mu, sd = float(s.mean()), float(s.std())
        check(np.isfinite([mu, sd]).all() and sd > 1e-12, 'Invalid Dev scale')
        return mu, sd

    def z(s, v):
        mu, sd = fit_scale(v)
        return (np.asarray(s, dtype=np.float64)-mu)/sd

    def check_metric(actual, reference, msg, approximate=False):
        # Saved score comparisons should be exact. Recreated NN inference may
        # differ slightly across CPU/GPU, PyTorch, and TF32 settings.
        etol, dtol = (.03, .001) if approximate else (1e-7, 1e-9)
        check(abs(actual['eer_pct']-float(reference['eer_pct'])) <= etol
              and abs(actual['minDCF']-float(reference['minDCF'])) <= dtol,
              f'{msg}: reproduced={actual}, saved={dict(reference)}')

    def compare(s, v, y, prior, few=False):
        L, P, B, A = (s[k] for k in ('LDA','PLDA','baseline','Adapter'))
        l, p, q, t = (z(s[k],v[k]) for k in ('LDA','PLDA','baseline','Adapter'))
        controls = [.5*(L+B), .5*(l+q), .5*(p+q), (l*(1/3)+q*(1/3)+p*(1/3))]
        adapted = [.5*(L+A), .5*(l+t), .5*(p+t), (l*(1/3)+t*(1/3)+p*(1/3))]
        for k in ('LDA','PLDA','baseline','Adapter'):
            key = 'Adapter_early' if few and k=='Adapter' else k
            check_metric(a.metrics(s[k],y),prior.loc[key],key,approximate=few)
        rows = []
        for (tag, name), c, r in zip(pairs, controls, adapted):
            cm, rm = a.metrics(c,y), a.metrics(r,y)
            key = name + ('_common_early' if few else '')
            check_metric(rm,prior.loc[key],key,approximate=few)
            rows.append(dict(comparison=tag, baseline_fusion_eer=cm['eer_pct'],
                adapter_fusion_eer=rm['eer_pct'], eer_gain_pp=cm['eer_pct']-rm['eer_pct'],
                baseline_fusion_minDCF=cm['minDCF'], adapter_fusion_minDCF=rm['minDCF'],
                minDCF_gain=cm['minDCF']-rm['minDCF']))
        return pd.DataFrame(rows)

    def read_base(enc,slug,feat):
        # Read only original validation embeddings, not nxt.dev(), which fits
        # statistical models when its in-memory cache is empty.
        if slug=='ecapa':
            cache=n.root/'exp'/'speaker50_wide384_finetune_afsc_duration'/'cache'
            val=cache/f'{feat}_eval_embeddings.npz'
        else:
            cache=n.root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/'cache'
            val=cache/f'{feat}_eval_fixed_30s_end_aligned_chunk_mean.npz'
        xv,yv,iv=a.load_dev_cache(val)
        check(xv.shape==(354,192) and len(set(yv))==59,'Dev validation cache mismatch')
        vi,vj,vy=a.controlled_pairs(yv)
        check(len(vy)==7756 and int(vy.sum())==885,'Dev trial count mismatch')
        vb=a.cosine(xv,vi,vj)
        # Epoch zero is the identity adapter: check Dev trial order if available.
        if slug=='ecapa':
            f=n.root/'exp'/'speaker50_wide384_finetune_afsc_duration'/f'{feat}_wide384_drop040'/'wide_h384_drop040'/'seed_1234'/'scores_all_epochs.npz'
        else:
            f=n.root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/feat/'adapter_once_10_epochs'/'scores_all_epochs.npz'
        if f.is_file():
            with np.load(f,allow_pickle=False) as d:
                check(np.array_equal(d['labels'],vy),'Dev labels mismatch')
                row=np.flatnonzero(d['epochs']==0)
                check(len(row)==1 and np.allclose(d['adapter_score_matrix'][row[0]],vb,atol=2e-5,rtol=0),'Dev trial order mismatch')
        y,old,_=a.read_scores(n.root,enc,feat)
        saved=load_npz(n.out/f'{slug}_{feat}_backend_scores.npz')
        a.official_counts(y)
        check(np.array_equal(y,saved['labels']),'Eval labels mismatch')
        return vb,vy,y,old,saved

    def eval_embeddings(slug,feat,saved,baseline):
        # Needed only for few-speaker models when Eval scores were not saved.
        if slug=='ecapa':
            with np.load(n.root/a.ECAPA/'cache'/a.MODE/f'pretrained_{feat}_sitw_eval_{a.MODE}.npz',allow_pickle=False) as f:
                x=f['embs'].astype(np.float64); ids=f['utt_ids'].astype(str)
        else:
            with np.load(n.root/a.OTHER/slug/'cache'/f'{feat}_eval_fixed_30s_chunk_mean.npz',allow_pickle=True) as f:
                x=f['embeddings'].astype(np.float64); ids=f['labels_or_ids'].astype(str)
        ref=saved['utt_ids'].astype(str)
        check(x.shape==(2883,192) and len(set(ids))==2883 and set(ids)==set(ref),'Eval cache mismatch')
        lookup={u:i for i,u in enumerate(ids)}
        i=np.array([lookup[u] for u in ref[saved['enroll_idx']]])
        j=np.array([lookup[u] for u in ref[saved['test_idx']]])
        check(np.allclose(a.cosine(x,i,j),baseline,atol=2e-6,rtol=0),'Official Eval trial order mismatch')
        return x,i,j

    results, errors = [], []
    subsets = json.loads((n.out/'combinations_v1'/'F_subsets.json').read_text()) if include_few else []
    if include_few:
        check(len(subsets)==9 and {(int(r['speakers']),int(r['subset_seed'])) for r in subsets}=={(k,s) for k in (10,20,40) for s in (1234,2027,3407)},'Expected nine original speaker subsets')
    with threadpool_limits(limits=2):
        for enc,feat,slug in n.conditions:
            print('\n=== R:',enc,feat,'===',flush=True)
            try:
                vb,vy,y,old,saved=read_base(enc,slug,feat)
                stem=f'N_triple_fusion_{slug}_{feat}'
                d=load_npz(src/f'{stem}_dev_scores.npz')
                check(np.array_equal(d['labels'],vy),'N Dev labels mismatch')
                v=dict(baseline=vb,LDA=d['LDA'],PLDA=d['PLDA'],Adapter=d['Adapter'])
                s=dict(baseline=old[0],LDA=saved['lda_scores'],PLDA=saved['plda_scores'],Adapter=old[2])
                prior=pd.read_csv(src/f'{stem}_eval.csv').set_index('method')
                r=compare(s,v,y,prior)
                results.append(r.assign(encoder=enc,feature=feat,speakers=119,subset_seed=-1))
                print('119 speakers\n',r.round(5).to_string(index=False),flush=True)
            except Exception as ex:
                traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,speakers=119,subset_seed=-1,error=repr(ex)))
                continue
            if not include_few: continue
            try:
                x,i,j=eval_embeddings(slug,feat,saved,old[0])
            except Exception as ex:
                traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,speakers=-1,subset_seed=-1,error=repr(ex))); continue
            for rec in subsets:
                count,seed=int(rec['speakers']),int(rec['subset_seed'])
                suffix=f'{slug}_{feat}_n{count}_s{seed}'
                o='O_few_classical_'+suffix; p='P_few_adapter_'+suffix
                try:
                    info=json.loads((src/f'{p}_selected.json').read_text())
                    check(info['subset']==rec and info['classical_source']==o,'Speaker subset mismatch')
                    step=int(info['common_adapter_step'])
                    d=load_npz(src/f'{p}_dev_scores.npz')
                    check(np.array_equal(d['labels'],vy),'P Dev labels mismatch')
                    v=dict(baseline=vb,LDA=d['LDA'],PLDA=d['PLDA'],Adapter=d[f'Adapter_step{step}'])
                    prior=pd.read_csv(src/f'{p}_eval.csv').set_index('method')
                    if (src/f'{p}_scores.npz').is_file():
                        es=load_npz(src/f'{p}_scores.npz')
                        check(np.array_equal(es['labels'],y) and np.array_equal(es['utt_ids'][es['enroll_idx']].astype(str),saved['utt_ids'][saved['enroll_idx']].astype(str)) and np.array_equal(es['utt_ids'][es['test_idx']].astype(str),saved['utt_ids'][saved['test_idx']].astype(str)),'Saved P Eval trial order mismatch')
                        s=dict(baseline=old[0],LDA=es['LDA'],PLDA=es['PLDA'],Adapter=es['Adapter_early'])
                    else:
                        m=load_npz(src/f'{o}_models.npz')
                        L=a.cosine((x-m['lda_mu'])@m['lda_w'],i,j)
                        P=a.plda_score({k[5:]:vv for k,vv in m.items() if k.startswith('plda_')},x,i,j)
                        ck=b.load_pt(src/f'{p}_models.pt')
                        check(int(ck['selected_steps']['Adapter'])==step,'Checkpoint selection mismatch')
                        model=b.fresh_model(ck['checkpoints'][step]).to(n.device)
                        A=a.cosine(b.transform(model,b.l2(x)),i,j)
                        del model,ck
                        s=dict(baseline=old[0],LDA=L,PLDA=P,Adapter=A)
                    r=compare(s,v,y,prior,few=True)
                    results.append(r.assign(encoder=enc,feature=feat,speakers=count,subset_seed=seed,adapter_steps=step))
                    print('Completed',suffix,'steps',step,flush=True)
                except Exception as ex:
                    traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,speakers=count,subset_seed=seed,error=repr(ex)))
    check(bool(results),'No completed R comparisons')
    runs=pd.concat(results,ignore_index=True)
    runs['eer_win']=runs.eer_gain_pp>1e-10
    runs['minDCF_win']=runs.minDCF_gain>1e-12
    groups=['speakers','comparison']
    def summary(df,by):
        return df.groupby(by).agg(runs=('eer_gain_pp','size'),
            baseline_fusion_eer=('baseline_fusion_eer','mean'),adapter_fusion_eer=('adapter_fusion_eer','mean'),
            eer_gain_pp=('eer_gain_pp','mean'),eer_gain_std=('eer_gain_pp','std'),eer_wins=('eer_win','sum'),
            baseline_fusion_minDCF=('baseline_fusion_minDCF','mean'),adapter_fusion_minDCF=('adapter_fusion_minDCF','mean'),
            minDCF_gain=('minDCF_gain','mean'),minDCF_gain_std=('minDCF_gain','std'),minDCF_wins=('minDCF_win','sum')).reset_index()
    agg=summary(runs,groups)
    by_model=summary(runs,['encoder','feature']+groups)
    agg['expected_runs']=agg.speakers.map({119:6,10:18,20:18,40:18})
    agg['complete']=agg.runs==agg.expected_runs
    runs.to_csv(dest/'R_paired_runs.csv',index=False)
    agg.to_csv(dest/'R_summary.csv',index=False)
    by_model.to_csv(dest/'R_by_model.csv',index=False)
    pd.DataFrame(errors,columns=['encoder','feature','speakers','subset_seed','error']).to_csv(dest/'R_errors.csv',index=False)
    print('\n=== Positive gain means Adapter fusion is better ===\n',agg.round(5).to_string(index=False),flush=True)
    print('Errors:',errors,flush=True)
    report=n.out/'SITW_R_BASELINE_FUSION_RESULTS.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(dest.glob('R_*.csv')): archive.write(f,f.name)
    print('Saved:',report,flush=True)
    return runs,agg,report

