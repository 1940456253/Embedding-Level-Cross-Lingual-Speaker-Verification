"""SITW follow-up M-P. Reuses verified embeddings and earlier implementations.
Selection uses the existing 59-speaker Dev validation set only. Eval is scored
with frozen settings. Old results are not modified. Few-speaker counts refer
only to the fit subset, not the additional validation speakers.
"""
from pathlib import Path
import json, zipfile, traceback, hashlib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

LDA_REG=(.001,.01,.05,.1,.25,.5)
PLDA_REG=(.01,.05,.1,.25,.5)
STEPS=tuple(range(0,101,10))+tuple(range(200,1001,100))
VERSION='v3_20261129_r1'


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def dump(path,obj):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(path)


def save_csv(path,df):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    df.to_csv(tmp,index=False); tmp.replace(path)


def save_npz(path,**data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)


def save_pt(path,data):
    path=Path(path); tmp=path.with_name(path.name+'.tmp'); torch.save(data,tmp); tmp.replace(path)


def scale_fit(s):
    s=np.asarray(s,dtype=np.float64); mu,sd=float(s.mean()),float(s.std())
    require(np.isfinite(mu) and np.isfinite(sd) and sd>1e-12,'Degenerate validation scores')
    return [mu,sd]


def scaled(s,p):return (np.asarray(s,dtype=np.float64)-p[0])/p[1]


def fusion(scores,scales,weights):
    require(len(scores)==len(scales)==len(weights) and np.isclose(sum(weights),1),'Invalid weights')
    return sum(float(w)*scaled(s,p) for s,p,w in zip(scores,scales,weights))


def select(table,extra):
    return table.sort_values(['eer_pct','minDCF']+list(extra),kind='stable').iloc[0]


def weights_grid(k):
    if k==2:return [(i/10,(10-i)/10) for i in range(11)]
    if k==3:return [(i/10,j/10,(10-i-j)/10) for i in range(11) for j in range(11-i)]
    raise ValueError(k)


def weight_search(a,vs,y):
    ss=[scale_fit(v) for v in vs]; rows=[]; k=len(vs)
    for w in weights_grid(k):
        rows.append(dict(**{f'w{i}':p for i,p in enumerate(w)},tie=sum((p-1/k)**2 for p in w),**a.metrics(fusion(vs,ss,w),y)))
    tab=pd.DataFrame(rows); r=select(tab,['tie']+[f'w{i}' for i in range(k)])
    return ss,[float(r[f'w{i}']) for i in range(k)],tab


def snap(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}


class CompleteExperiments:
    def __init__(self,nxt,save_eval_scores=False):
        self.n=nxt; self.a=nxt.a; self.b=nxt.b
        self.dest=nxt.out/'combinations_v3'; self.dest.mkdir(parents=True,exist_ok=True)
        self.save_eval_scores=bool(save_eval_scores)
        self.conditions=list(nxt.conditions)
        p=nxt.prev/'F_subsets.json'; self.subsets=json.loads(p.read_text())
        require(len(self.subsets)==9 and {(int(r['subset_seed']),int(r['speakers'])) for r in self.subsets}=={(s,n) for s in (1234,2027,3407) for n in (10,20,40)},'Unexpected F subsets')
        self.config=dict(version=VERSION,subsets_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         lda_reg=list(LDA_REG),plda_reg=list(PLDA_REG),plda_dim='unique min(d,n-1) for d in (2,4,8,16,32,48)',
                         steps=list(STEPS),fit_seed=1234,validation_speakers=59,
                         fixed_equal_weights=True,save_eval_scores=self.save_eval_scores,
                         backend='same audit metrics, LDA, and Gaussian PLDA as previous runs')
        cf=self.dest/'config.json'
        if cf.is_file():
            old=json.loads(cf.read_text()); require(old==self.config,'Existing v3 config differs; preserve old folder and use same config')
        else:dump(cf,self.config)
        print('Output:',self.dest,'Device:',nxt.device,flush=True)

    def _done(self,stem,required):
        p=self.dest/f'{stem}_complete.json'
        if not p.is_file():return False
        require(json.loads(p.read_text())['version']==VERSION,'Completion version mismatch')
        require(all((self.dest/f'{stem}_{s}').is_file() for s in required),'Incomplete saved result: '+stem)
        return True

    def _finish(self,stem,rows,metadata):
        r=pd.DataFrame(rows); save_csv(self.dest/f'{stem}_eval.csv',r)
        dump(self.dest/f'{stem}_complete.json',dict(version=VERSION,**metadata))
        return r

    def _score_rows(self,scores,e):
        return [dict(method=k,**self.a.metrics(s,e['y'])) for k,s in scores.items()]

    def _store_scores(self,stem,scores,e):
        if self.save_eval_scores:
            save_npz(self.dest/f'{stem}_scores.npz',labels=e['y'],utt_ids=e['ids'],enroll_idx=e['i'],test_idx=e['j'],**scores)

    def _all6(self,tag,fn):
        rows=[]; errors=[]
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.conditions:
                stem=f'{tag}_{slug}_{feat}'
                try:
                    r=fn(stem,enc,slug,feat); rows.append(r.assign(encoder=enc,feature=feat))
                except Exception as ex:
                    traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,error=repr(ex)))
        save_csv(self.dest/f'{tag}_errors.csv',pd.DataFrame(errors,columns=['encoder','feature','error']))
        if not rows:raise RuntimeError(f'All {tag} failed')
        r=pd.concat(rows,ignore_index=True); save_csv(self.dest/f'{tag}_all6_eval.csv',r)
        print(tag,'Completed',len(rows),'/6; errors:',errors,flush=True);return r

    def _full_fusion(self,tag,triple):
        def one(stem,enc,slug,feat):
            required=['eval.csv','selected.json','dev_weights.csv','dev_scores.npz']+(['scores.npz'] if self.save_eval_scores else [])
            if self._done(stem,required):print('SKIP',stem);return pd.read_csv(self.dest/f'{stem}_eval.csv')
            d=self.n.dev(slug,feat); ad=self.n.original_dev_scores(slug,feat)
            vs=[d['ls'],ad]+([d['ps']] if triple else [])
            ss,w,tab=weight_search(self.a,vs,d['vy']); k=len(vs); ew=[1/k]*k
            name='LDA_Adapter_PLDA' if triple else 'LDA_Adapter'
            save_csv(self.dest/f'{stem}_dev_weights.csv',tab)
            save_npz(self.dest/f'{stem}_dev_scores.npz',labels=d['vy'],LDA=d['ls'],Adapter=ad,PLDA=d['ps'])
            dump(self.dest/f'{stem}_selected.json',dict(order=['LDA','Adapter']+(['PLDA'] if triple else []),scales=ss,weights=w,equal_weights=ew,selection='Dev EER then MinDCF; tie closest to equal; no Eval tuning'))
            e=self.n.evaluation(enc,slug,feat); ts=[e['ls'],e['old'][2]]+([e['ps']] if triple else [])
            sl,sa,sp=scale_fit(d['ls']),scale_fit(ad),scale_fit(d['ps'])
            scores={'baseline':e['old'][0],'zscore':e['old'][1],'Adapter':ts[1],'LDA':ts[0],'PLDA':e['ps'],
                    'LDA_Adapter_raw50':.5*(ts[0]+ts[1]),
                    'LDA_Adapter_z50':fusion(ts[:2],[sl,sa],[.5,.5]),
                    'LDA_PLDA_z50':fusion([ts[0],e['ps']],[sl,sp],[.5,.5]),
                    'PLDA_Adapter_z50':fusion([e['ps'],ts[1]],[sp,sa],[.5,.5]),
                    name+'_dev_weight':fusion(ts,ss,w)}
            if triple:scores[name+'_z_equal']=fusion(ts,ss,ew)
            self._store_scores(stem,scores,e); r=self._finish(stem,self._score_rows(scores,e),dict(encoder=enc,feature=feat))
            print(stem,'\n',r.round(4).to_string(index=False),flush=True);return r
        return self._all6(tag,one)

    def lda_adapter_standardized(self):return self._full_fusion('M_LDA_Adapter_standardized',False)
    def triple_fusion(self):return self._full_fusion('N_triple_fusion',True)

    def _subset(self,d,rec):
        n=int(rec['speakers']); ix=np.isin(d['yt'],rec['speaker_ids']); x=d['xt'][ix]; y=d['yt'][ix]
        require(len(x)==int(rec['utterances']) and set(y)==set(rec['speaker_ids']) and len(set(y))==n,'F subset mismatch')
        require(not set(y)&set(d['yv']),'Validation speaker overlap')
        return x,y

    def _fit_classical(self,stem,d,x,y):
        a=self.a; v=d['xv']; i,j,l=d['vi'],d['vj'],d['vy']; n=len(set(y))
        rows=[]; lmodels={}; ls={}; pmodels={}; ps={}
        for reg in LDA_REG:
            mu,w=a.fit_lda(x,y,reg); s=a.cosine((v-mu)@w,i,j)
            lmodels[reg]=(mu,w); ls[reg]=s; rows.append(dict(method='LDA',dim=x.shape[1],reg=reg,**a.metrics(s,l)))
        dims=sorted(set(min(q,n-1) for q in (2,4,8,16,32,48)))
        for dim in dims:
            for reg in PLDA_REG:
                p=a.plda_fit(x,y,dim,reg,iters=30); s=a.plda_score(p,v,i,j)
                pmodels[dim,reg]=p; ps[dim,reg]=s; rows.append(dict(method='PLDA',dim=dim,reg=reg,**a.metrics(s,l)))
        tab=pd.DataFrame(rows); lr=select(tab[tab.method=='LDA'],['reg']); pr=select(tab[tab.method=='PLDA'],['dim','reg'])
        lk=float(lr.reg); pk=(int(pr.dim),float(pr.reg))
        fl=float(d['sel']['LDA']['reg']); fp=(min(int(d['sel']['PLDA']['dim']),n-1),float(d['sel']['PLDA']['reg']))
        require(fl in lmodels and fp in pmodels,'Previous fixed settings not in grid')
        mu,w=lmodels[lk]; fm,fw=lmodels[fl]; p=pmodels[pk]; p0=pmodels[fp]
        # Sequential classical baseline: fit PLDA in fixed selected LDA space.
        zx=self.b.l2((x-mu)@w); zv=self.b.l2((v-mu)@w); seqmodels={}; seqscores={}; sr=[]
        for dim in dims:
            for reg in PLDA_REG:
                pp=a.plda_fit(zx,y,dim,reg,iters=30); s=a.plda_score(pp,zv,i,j)
                seqmodels[dim,reg]=pp;seqscores[dim,reg]=s;sr.append(dict(method='LDA_then_PLDA',dim=dim,reg=reg,**a.metrics(s,l)))
        rr=select(pd.DataFrame(sr),['dim','reg']); sk=(int(rr.dim),float(rr.reg)); seq=seqmodels[sk]
        save_csv(self.dest/f'{stem}_dev_grid.csv',pd.concat([tab,pd.DataFrame(sr)],ignore_index=True))
        vl,vp=ls[lk],ps[pk]; vs=seqscores[sk]
        sc,ww,wt=weight_search(a,[vl,vp],l); save_csv(self.dest/f'{stem}_dev_weights.csv',wt)
        info=dict(LDA=dict(reg=lk,dev_eer=float(lr.eer_pct),dev_minDCF=float(lr.minDCF)),
                  PLDA=dict(dim=pk[0],reg=pk[1],dev_eer=float(pr.eer_pct),dev_minDCF=float(pr.minDCF)),
                  LDA_then_PLDA=dict(dim=sk[0],reg=sk[1],dev_eer=float(rr.eer_pct),dev_minDCF=float(rr.minDCF)),
                  fixed=dict(lda_reg=fl,plda_dim=fp[0],plda_reg=fp[1]),
                  fusion_scales=sc,fusion_weights=ww,fit_speakers=n,extra_validation_speakers=len(set(d['yv'])))
        dump(self.dest/f'{stem}_selected.json',info)
        models=dict(lda_mu=mu,lda_w=w,fixed_lda_mu=fm,fixed_lda_w=fw)
        for name,model in [('plda',p),('fixed_plda',p0),('seq',seq)]:models.update({name+'_'+k:v for k,v in model.items()})
        save_npz(self.dest/f'{stem}_models.npz',**models)
        save_npz(self.dest/f'{stem}_dev_scores.npz',labels=l,LDA=vl,PLDA=vp,LDA_then_PLDA=vs,LDA_fixed=ls[fl],PLDA_fixed=ps[fp])
        return info,models,dict(LDA=vl,PLDA=vp,LDA_then_PLDA=vs,LDA_fixed=ls[fl],PLDA_fixed=ps[fp])

    def _classical_eval(self,models,e):
        a=self.a; x=e['xe']; i,j=e['i'],e['j']
        def p(name):return {k[len(name)+1:]:v for k,v in models.items() if k.startswith(name+'_')}
        z=(x-models['lda_mu'])@models['lda_w']; z0=(x-models['fixed_lda_mu'])@models['fixed_lda_w']
        return dict(baseline=e['old'][0],LDA=a.cosine(z,i,j),PLDA=a.plda_score(p('plda'),x,i,j),
                    LDA_then_PLDA=a.plda_score(p('seq'),self.b.l2(z),i,j),LDA_fixed=a.cosine(z0,i,j),PLDA_fixed=a.plda_score(p('fixed_plda'),x,i,j))

    def _classical_stem(self,slug,feat,rec):return f'O_few_classical_{slug}_{feat}_n{int(rec["speakers"])}_s{int(rec["subset_seed"])}'

    def _classical_one(self,stem,enc,slug,feat,rec):
        required=['eval.csv','models.npz','dev_scores.npz','selected.json','dev_grid.csv','dev_weights.csv']+(['scores.npz'] if self.save_eval_scores else [])
        if self._done(stem,required):print('SKIP',stem);return pd.read_csv(self.dest/f'{stem}_eval.csv')
        d=self.n.dev(slug,feat); x,y=self._subset(d,rec)
        info,m,v=self._fit_classical(stem,d,x,y)
        e=self.n.evaluation(enc,slug,feat); s=self._classical_eval(m,e)
        scales=info['fusion_scales']; s['LDA_PLDA_z50']=fusion([s['LDA'],s['PLDA']],scales,[.5,.5]);s['LDA_PLDA_dev_weight']=fusion([s['LDA'],s['PLDA']],scales,info['fusion_weights'])
        s['LDA_PLDA_fixed_z50']=fusion([s['LDA_fixed'],s['PLDA_fixed']],[scale_fit(v['LDA_fixed']),scale_fit(v['PLDA_fixed'])],[.5,.5])
        self._store_scores(stem,s,e); r=self._finish(stem,self._score_rows(s,e),dict(subset=rec,encoder=enc,feature=feat))
        print(stem,'selected',info['LDA'],info['PLDA'],'\n',r.round(4).to_string(index=False),flush=True);return r

    def _few_loop(self,tag,fn,conditions=None):
        # conditions filter is optional for pilot/resume; existing results are always included in summary.
        use=set(conditions) if conditions is not None else {(slug,feat) for _,feat,slug in self.conditions}
        require(use<={(slug,feat) for _,feat,slug in self.conditions},'Unknown condition')
        errors=[]; rows=[]
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.conditions:
                for rec in self.subsets:
                    n=int(rec['speakers']); seed=int(rec['subset_seed']); stem=f'{tag}_{slug}_{feat}_n{n}_s{seed}'
                    try:
                        if (slug,feat) in use:r=fn(stem,enc,slug,feat,rec)
                        elif (self.dest/f'{stem}_complete.json').is_file():r=pd.read_csv(self.dest/f'{stem}_eval.csv')
                        else:continue
                        rows.append(r.assign(encoder=enc,feature=feat,speakers=n,subset_seed=seed,utterances=int(rec['utterances'])))
                    except Exception as ex:
                        traceback.print_exc();errors.append(dict(encoder=enc,feature=feat,speakers=n,subset_seed=seed,error=repr(ex)))
        save_csv(self.dest/f'{tag}_errors.csv',pd.DataFrame(errors,columns=['encoder','feature','speakers','subset_seed','error']))
        if not rows:raise RuntimeError(f'No completed {tag} runs')
        r=pd.concat(rows,ignore_index=True);save_csv(self.dest/f'{tag}_runs.csv',r)
        summary=r.groupby(['encoder','feature','speakers','method']).agg(runs=('eer_pct','size'),eer_mean=('eer_pct','mean'),eer_std=('eer_pct','std'),minDCF_mean=('minDCF','mean'),minDCF_std=('minDCF','std')).reset_index()
        save_csv(self.dest/f'{tag}_summary.csv',summary)
        # Macro average over the six conditions: only publish when all 54 runs exist.
        if len(rows)==54:
            macro=summary.groupby(['speakers','method']).agg(conditions=('encoder','size'),eer_mean=('eer_mean','mean'),minDCF_mean=('minDCF_mean','mean')).reset_index()
            save_csv(self.dest/f'{tag}_macro_all6.csv',macro)
        print(tag,'Completed',len(rows),'/54; errors:',errors,flush=True);return summary

    def few_classical(self,conditions=None):return self._few_loop('O_few_classical',self._classical_one,conditions)

    def _adapter_one(self,stem,enc,slug,feat,rec):
        required=['eval.csv','models.pt','selected.json','dev_curve.csv','dev_scores.npz']+(['scores.npz'] if self.save_eval_scores else [])
        if self._done(stem,required):print('SKIP',stem);return pd.read_csv(self.dest/f'{stem}_eval.csv')
        d=self.n.dev(slug,feat); x,y=self._subset(d,rec); a=self.a
        cs=self._classical_stem(slug,feat,rec)
        require(self._done(cs,['eval.csv','models.npz','dev_scores.npz','selected.json']), 'Run experiment O first for '+cs)
        info=json.loads((self.dest/f'{cs}_selected.json').read_text())
        with np.load(self.dest/f'{cs}_models.npz',allow_pickle=False) as f:models={k:f[k] for k in f.files}
        with np.load(self.dest/f'{cs}_dev_scores.npz',allow_pickle=False) as f:
            require(np.array_equal(f['labels'],d['vy']),'Dev labels mismatch'); vs={k:f[k] for k in f.files if k!='labels'}
        vl,vp,vf=vs['LDA'],vs['PLDA'],vs['LDA_fixed']; sl,sp=scale_fit(vl),scale_fit(vp)
        rows=[]; states={}; scores_dev={}
        def combinations(s,lda,plda,lda_fixed,sa):
            return {'Adapter':s,'LDA_Adapter_raw50':.5*(lda+s),
                    'LDA_Adapter_z50':fusion([lda,s],[sl,sa],[.5,.5]),
                    'PLDA_Adapter_z50':fusion([plda,s],[sp,sa],[.5,.5]),
                    'LDA_Adapter_PLDA_z_equal':fusion([lda,s,plda],[sl,sa,sp],[1/3]*3),
                    'LDA_fixed_Adapter_raw50':.5*(lda_fixed+s)}
        def observe(step,m,stats):
            s=a.cosine(self.b.transform(m,self.b.l2(d['xv'])),d['vi'],d['vj']); sa=scale_fit(s)
            states[step]=snap(m);scores_dev[step]=s
            for method,v in combinations(s,vl,vp,vf,sa).items():rows.append(dict(step=step,method=method,**stats,**a.metrics(v,d['vy'])))
        self.n.trajectory(x,y,self.b.fresh_model,1234,STEPS,observe)
        require(set(states)==set(STEPS),'Incomplete Adapter training trajectory')
        curve=pd.DataFrame(rows);save_csv(self.dest/f'{stem}_dev_curve.csv',curve)
        names=list(curve.method.unique()); chosen={}
        for name in names:
            r=select(curve[curve.method==name],['step']); step=int(r.step)
            chosen[name]=dict(step=step,dev_eer=float(r.eer_pct),dev_minDCF=float(r.minDCF),adapter_scale=scale_fit(scores_dev[step]))
        needed=sorted({900}|{v['step'] for v in chosen.values()})
        dump(self.dest/f'{stem}_selected.json',dict(subset=rec,fit_seed=1234,classical_source=cs,lda_scale=sl,plda_scale=sp,
            common_adapter_step=chosen['Adapter']['step'],per_method=chosen,fixed_steps=900,extra_validation_speakers=len(set(d['yv'])),
            selection='Dev EER, then MinDCF, then fewer updates; equal weights; all checkpoints use identical training'))
        save_pt(self.dest/f'{stem}_models.pt',dict(checkpoints={k:states[k] for k in needed},selected_steps={k:v['step'] for k,v in chosen.items()}))
        save_npz(self.dest/f'{stem}_dev_scores.npz',labels=d['vy'],LDA=vl,PLDA=vp,LDA_fixed=vf,
                 **{f'Adapter_step{k}':scores_dev[k] for k in needed})
        # Access Eval only after selecting all checkpoints and scales on Dev.
        e=self.n.evaluation(enc,slug,feat); es=self._classical_eval(models,e); le,pe,fe=es['LDA'],es['PLDA'],es['LDA_fixed']
        es['LDA_PLDA_z50']=fusion([le,pe],info['fusion_scales'],[.5,.5])
        es['LDA_PLDA_dev_weight']=fusion([le,pe],info['fusion_scales'],info['fusion_weights'])
        es['LDA_PLDA_fixed_z50']=fusion([fe,es['PLDA_fixed']],[scale_fit(vf),scale_fit(vs['PLDA_fixed'])],[.5,.5])
        ev={}
        for k in needed:
            m=self.b.fresh_model(states[k]).to(self.n.device)
            v=a.cosine(self.b.transform(m,self.b.l2(e['xe'])),e['i'],e['j']); ev[k]=combinations(v,le,pe,fe,scale_fit(scores_dev[k])); del m
        common=chosen['Adapter']['step']
        for name in names:
            es[name+'_900']=ev[900][name]
            if name!='Adapter':es[name+'_common_early']=ev[common][name]
            es[name+'_early']=ev[chosen[name]['step']][name]
        self._store_scores(stem,es,e);r=self._finish(stem,self._score_rows(es,e),dict(subset=rec,encoder=enc,feature=feat))
        print(stem,'selected updates:',{k:v['step'] for k,v in chosen.items()},'\n',r.round(4).to_string(index=False),flush=True);return r

    def few_adapter(self,conditions=None):return self._few_loop('P_few_adapter',self._adapter_one,conditions)

    def full_summary(self):
        """One table of 119-speaker results, avoiding duplicate methods and naming GLU variants."""
        out=[]; missing=[]
        def add(path,mapping):
            if not path.is_file():missing.append(str(path));return
            t=pd.read_csv(path); r=t[t.method.isin(mapping)].copy();r['method']=r.method.map(mapping)
            require(not r.duplicated(['encoder','feature','method']).any(),'Duplicate rows: '+str(path))
            out.append(r[['encoder','feature','method','eer_pct','minDCF']].assign(source=path.name))
        add(self.n.out/'all6_backend_eval.csv',{k:k for k in ('baseline','zscore','adapter','fusion','LDA','PLDA')})
        add(self.n.prev/'A_all6_eval.csv',{'LDA_Adapter_50_50':'LDA_Adapter_raw50'})
        p=self.n.out/'combinations_v2'
        add(p/'G_LDA_PLDA_fusion_all6_eval.csv',{k:k for k in ('LDA_PLDA_z50','LDA_PLDA_dev_weight')})
        add(p/'H_PLDA_Adapter_fusion_all6_eval.csv',{k:k for k in ('PLDA_Adapter_z50','PLDA_Adapter_dev_weight')})
        add(p/'I_LDA_then_PLDA_all6_eval.csv',{'LDA_then_PLDA':'LDA_then_PLDA'})
        for f,tag in [('K_Shetty_GLU','Shetty_GLU'),('L_residual_GLU','Residual_GLU')]:
            add(p/f'{f}_all6_eval.csv',{k:k.replace('GLU',tag) for k in ('GLU','Zscore_GLU_50_50','LDA_GLU_50_50','PLDA_GLU_z50')})
        add(self.dest/'M_LDA_Adapter_standardized_all6_eval.csv',{k:k for k in ('LDA_Adapter_z50','LDA_Adapter_dev_weight')})
        add(self.dest/'N_triple_fusion_all6_eval.csv',{k:k for k in ('LDA_Adapter_PLDA_z_equal','LDA_Adapter_PLDA_dev_weight')})
        r=pd.concat(out,ignore_index=True);require(not r.duplicated(['encoder','feature','method']).any(),'Summary duplicates')
        save_csv(self.dest/'all119_eval.csv',r)
        g=r.groupby('method').agg(conditions=('encoder','size'),eer_mean=('eer_pct','mean'),minDCF_mean=('minDCF','mean')).reset_index()
        save_csv(self.dest/'all119_summary.csv',g)
        dump(self.dest/'all119_summary_status.json',dict(missing=missing,incomplete_methods=g[g.conditions!=6].method.tolist()))
        print('119-speaker summary (means over available conditions; check counts)\n',g.round(4).to_string(index=False),flush=True)
        return g

    def report(self,full=False):
        self.full_summary()
        p=Path('/content/SITW_COMPLETE_RESULTS_20261129'+('_FULL' if full else '')+'.zip')
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.dest.rglob('*')):
                if f.is_file() and not f.name.endswith('.tmp') and (full or f.suffix in ('.csv','.json')):z.write(f,f.relative_to(self.dest))
        print('Saved:',p,flush=True);return p
