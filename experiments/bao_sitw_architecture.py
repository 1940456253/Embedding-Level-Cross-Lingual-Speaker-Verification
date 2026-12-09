# Q: non-residual MLP, matched to K/L (119 speakers, all six conditions).
# Paste this whole cell after the G-L or M-P notebook's setup cell.
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

class PlainMLP_Q(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(192, 384)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.40)
        self.fc2 = nn.Linear(384, 192)
        # Standard nn.Linear initialization, as for non-residual GLU (K).
        # Do not zero the last layer: there is no identity skip connection.

    def forward(self, x):
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


def run_plain_mlp_Q(n):
    a, b = n.a, n.b
    dest = n.out / 'combinations_v4_plain_mlp'
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(version='Q_plain_mlp_v1', hidden=384, dropout=.4,
               residual=False, initialization='PyTorch nn.Linear default',
               loss='same nxt.trajectory SupCon + 0.05 identity MSE',
               selection='Dev zscore+adapter raw50 EER, as in K/L',
               selection_steps=list(range(0, 1001, 100)),
               ecapa_seeds=[1234,2027,3407], other_seeds=[1234], final_seed=1234,
               final_training_speakers=119, parameters=148032)
    def dump(p, obj):
        tmp = p.with_name(p.name+'.tmp')
        tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
        tmp.replace(p)
    def csv(p, df):
        tmp = p.with_name(p.name+'.tmp')
        df.to_csv(tmp, index=False)
        tmp.replace(p)
    def npz(p, **kw):
        tmp = p.with_name(p.name+'.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **kw)
        tmp.replace(p)
    def snap(m):
        return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    def require(ok, msg):
        if not ok: raise RuntimeError(msg)
    def fit_scale(s):
        s=np.asarray(s,dtype=np.float64)
        p=(float(s.mean()), float(s.std()))
        require(np.isfinite(p).all() and p[1]>1e-12,'Invalid Dev score scale')
        return p
    def z(s,p):
        return (np.asarray(s,dtype=np.float64)-p[0])/p[1]
    require(sum(p.numel() for p in PlainMLP_Q().parameters())==cfg['parameters'], 'Parameter count mismatch')
    config_path=dest/'config.json'
    if config_path.is_file():
        require(json.loads(config_path.read_text())==cfg,'Existing Q config differs')
    else:
        dump(config_path,cfg)
    steps=cfg['selection_steps']
    def one(enc,feat,slug):
        stem=f'Q_{slug}_{feat}'
        def path(s): return dest/f'{stem}_{s}'
        required=['eval.csv','model.pt','selected.json','dev_per_seed.csv','dev_selection.csv','dev_scores.npz','final_training.csv','scores.npz']
        if path('complete.json').is_file():
            require(json.loads(path('complete.json').read_text())['version']==cfg['version'], 'Q version mismatch')
            require(all(path(s).is_file() for s in required),'Q completion file has missing outputs')
            print('SKIP',stem,flush=True)
            return pd.read_csv(path('eval.csv'))
        d=n.dev(slug,feat)
        seeds=cfg['ecapa_seeds'] if slug=='ecapa' else cfg['other_seeds']
        ss={}; rows=[]
        # Epoch selection matches the previous K/L GLU comparison.
        for seed in seeds:
            def observe(step,m,stats):
                s=a.cosine(b.transform(m,b.l2(d['xv'])),d['vi'],d['vj'])
                require(np.isfinite(s).all(),'Nonfinite Dev score')
                ss.setdefault(step,[]).append(s)
                r=dict(seed=seed,step=step,**stats,**a.metrics(s,d['vy']))
                r['original_fusion_eer']=a.metrics(.5*(s+d['zs']),d['vy'])['eer_pct']
                rows.append(r)
                print(stem,'seed',seed,'step',step,'EER',round(r['eer_pct'],4),flush=True)
            n.trajectory(d['xt'],d['yt'],PlainMLP_Q,seed,steps,observe)
        csv(path('dev_per_seed.csv'),pd.DataFrame(rows))
        rs=[]
        for step,sl in sorted(ss.items()):
            s=np.mean(sl,axis=0)
            orig=a.metrics(.5*(s+d['zs']),d['vy'])
            lda=a.metrics(.5*(s+d['ls']),d['vy'])
            rs.append(dict(step=step,adapter_eer=a.metrics(s,d['vy'])['eer_pct'],
                           original_fusion_eer=orig['eer_pct'],original_fusion_minDCF=orig['minDCF'],
                           lda_fusion_eer=lda['eer_pct'],lda_fusion_minDCF=lda['minDCF']))
        tab=pd.DataFrame(rs)
        csv(path('dev_selection.csv'),tab)
        # K/L exclude step 0 for final training; same here.
        step=int(tab[tab.step>0].sort_values(['original_fusion_eer','step']).iloc[0].step)
        dv=ss[step][0]  # seed 1234, consistent with final refit and K/L score scaling
        dl,dp,dm=map(fit_scale,(d['ls'],d['ps'],dv))
        dump(path('selected.json'),dict(step=step,epochs=step//100,seeds=seeds,
             final_seed=1234,parameters=cfg['parameters'],selection=cfg['selection'],
             score_scales=dict(LDA=dl,PLDA=dp,MLP=dm),scale_seed=1234))
        npz(path('dev_scores.npz'),labels=d['vy'],steps=np.asarray(steps),seeds=np.asarray(seeds),
            mlp_scores=np.stack([np.stack(ss[k]) for k in steps]),
            lda_scores=d['ls'],plda_scores=d['ps'],zscore_scores=d['zs'])
        hist=[]
        m=n.trajectory(d['xa'],d['ya'],PlainMLP_Q,1234,list(range(100,step+1,100)),
                       lambda k,m,s:hist.append(dict(step=k,**s)))
        tmp=path('model.pt.tmp')
        torch.save(dict(state_dict=snap(m),step=step,parameters=cfg['parameters'],config=cfg),tmp)
        tmp.replace(path('model.pt'))
        csv(path('final_training.csv'),pd.DataFrame(hist))
        # Only after Dev selection: official Eval, using the prior verified trial order.
        e=n.evaluation(enc,slug,feat)
        s=a.cosine(b.transform(m,b.l2(e['xe'])),e['i'],e['j'])
        require(np.isfinite(s).all(),'Nonfinite Eval score')
        u,v,w=z(e['ls'],dl),z(e['ps'],dp),z(s,dm)
        scores=dict(baseline=e['old'][0],zscore=e['old'][1],
                    Residual_MLP=e['old'][2],Zscore_Residual_MLP_50_50=e['old'][3],
                    LDA=e['ls'],PLDA=e['ps'],LDA_Residual_MLP_50_50=.5*(e['ls']+e['old'][2]),
                    Plain_MLP=s,Zscore_Plain_MLP_50_50=.5*(e['old'][1]+s),
                    LDA_Plain_MLP_50_50=.5*(e['ls']+s),
                    LDA_Plain_MLP_z50=.5*(u+w),PLDA_Plain_MLP_z50=.5*(v+w),
                    LDA_PLDA_Plain_MLP_z_equal=(u+v+w)/3)
        # Save new scores; original scores already reside in the prior output folders.
        npz(path('scores.npz'),labels=e['y'],utt_ids=e['ids'],enroll_idx=e['i'],test_idx=e['j'],
            **{k:scores[k] for k in scores if 'Plain_MLP' in k})
        df=pd.DataFrame([dict(method=k,**a.metrics(t,e['y'])) for k,t in scores.items()])
        csv(path('eval.csv'),df)
        dump(path('complete.json'),dict(version=cfg['version'],encoder=enc,feature=feat))
        print(stem,'selected epochs:',step//100,'\n',df.round(4).to_string(index=False),flush=True)
        return df
    rows=[]; errors=[]
    with threadpool_limits(limits=2):
        for enc,feat,slug in n.conditions:
            try:
                rows.append(one(enc,feat,slug).assign(encoder=enc,feature=feat))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                errors.append(dict(encoder=enc,feature=feat,error=repr(exc)))
    csv(dest/'Q_errors.csv',pd.DataFrame(errors,columns=['encoder','feature','error']))
    require(bool(rows),'All Q conditions failed; see Q_errors.csv')
    res=pd.concat(rows,ignore_index=True)[['encoder','feature','method','eer_pct','minDCF']]
    csv(dest/'Q_all6_eval.csv',res)
    # Four architectures, exactly the same paired conditions and fusion definitions.
    mappings={
        'Plain_MLP':{'Plain_MLP':'alone','Zscore_Plain_MLP_50_50':'zscore_raw50','LDA_Plain_MLP_50_50':'lda_raw50','PLDA_Plain_MLP_z50':'plda_z50'},
        'Residual_MLP':{'Residual_MLP':'alone','Zscore_Residual_MLP_50_50':'zscore_raw50','LDA_Residual_MLP_50_50':'lda_raw50'},
    }
    parts=[]
    def add(df,arch,mp):
        t=df[df.method.isin(mp)].copy(); t['combination']=t.method.map(mp); t['architecture']=arch
        parts.append(t[['encoder','feature','architecture','combination','eer_pct','minDCF']])
    for arch,mp in mappings.items(): add(res,arch,mp)
    prior=n.out/'combinations_v2'
    for tag,arch in [('K_Shetty_GLU','Plain_GLU'),('L_residual_GLU','Residual_GLU')]:
        f=prior/f'{tag}_all6_eval.csv'
        if f.is_file():
            add(pd.read_csv(f),arch,{'GLU':'alone','Zscore_GLU_50_50':'zscore_raw50','LDA_GLU_50_50':'lda_raw50','PLDA_GLU_z50':'plda_z50'})
        else: print('MISSING prior comparison:',f,flush=True)
    f=prior/'H_PLDA_Adapter_fusion_all6_eval.csv'
    if f.is_file(): add(pd.read_csv(f),'Residual_MLP',{'PLDA_Adapter_z50':'plda_z50'})
    else: print('MISSING prior comparison:',f,flush=True)
    comp=pd.concat(parts,ignore_index=True)
    require(not comp.duplicated(['encoder','feature','architecture','combination']).any(),'Duplicate comparison rows')
    # Do not mix partial Q results with six-condition averages of previous models.
    comp=comp.merge(res[['encoder','feature']].drop_duplicates(),on=['encoder','feature'],how='inner')
    csv(dest/'Q_architecture_comparison.csv',comp)
    summary=comp.groupby(['architecture','combination']).agg(conditions=('eer_pct','size'),eer_mean=('eer_pct','mean'),minDCF_mean=('minDCF','mean')).reset_index()
    csv(dest/'Q_architecture_summary.csv',summary)
    print('\n=== Architecture comparison (check conditions=6) ===\n',summary.round(4).to_string(index=False),flush=True)
    print('Completed',len(rows),'/6; errors:',errors,flush=True)
    # Small downloadable report. Models and score arrays remain in Drive.
    report=n.out/'SITW_Q_PLAIN_MLP_RESULTS.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(dest.glob('*')):
            if f.is_file() and f.suffix in ('.csv','.json'):
                archive.write(f,f.name)
    print('Saved:',report,flush=True)
    return res,summary,report

