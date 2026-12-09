"""AC--AG: few-speaker metric objectives and score-only fusion.
Requires completed experiments O/P, V/Y/AA/AB and existing NextExperiments.
All old results read-only. No encoder inference or Eval-dependent selection.
"""
from pathlib import Path
import hashlib, json, traceback, zipfile
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

STEPS=tuple(range(0,101,10))+tuple(range(200,1001,100))
SEED=1234
FIXED_STEP=900
VERSION='AC_AG_v1_20261129'
TAGS={'Triplet':'V','LogisticAL':'Y','SupCon':'AA','NPLDA':'AB'}
FEW={'Triplet':'AC','LogisticAL':'AD'}


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):
    p=Path(p); t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)

def csv(p,x):
    p=Path(p);t=p.with_name(p.name+'.tmp');x.to_csv(t,index=False);t.replace(p)

def npz(p,**x):
    p=Path(p);t=p.with_name(p.name+'.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**x)
    t.replace(p)

def pt(p,x):
    p=Path(p);t=p.with_name(p.name+'.tmp');torch.save(x,t);t.replace(p)

def scale_fit(s):
    s=np.asarray(s,dtype=np.float64); v=[float(s.mean()),float(s.std())]
    require(np.isfinite(v).all() and v[1]>1e-12,'Invalid Dev scale');return v

def z(s,v):return (np.asarray(s,dtype=np.float64)-v[0])/v[1]
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

class FinalExperiments:
    def __init__(self,nxt,loss_module):
        self.n=nxt;self.a=nxt.a;self.b=nxt.b;self.loss=loss_module;self.device=nxt.device
        self.old=nxt.out/'combinations_v5_losses';self.fewdir=nxt.out/'combinations_v3'
        self.dest=nxt.out/'combinations_v6_final';self.dest.mkdir(parents=True,exist_ok=True)
        self.conditions=list(nxt.conditions)
        f=nxt.prev/'F_subsets.json';self.subsets=readj(f)
        require(len(self.subsets)==9 and {(int(r['speakers']),int(r['subset_seed'])) for r in self.subsets}=={(n,s) for n in (10,20,40) for s in (1234,2027,3407)},'Invalid original speaker subsets')
        # Config fixed in earlier 60-train/59-val loss experiment. No new margin/scale search.
        self.cfg=dict(version=VERSION,subset_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),steps=list(STEPS),seed=SEED,lr=.001,wd=.0001,identity=.05,pk=[8,4,100],few_config='reuse V/Y selected configuration per encoder/feature; tune step only on same 59 Dev validation speakers',fusion='fixed equal weights, Dev score z normalization; direct mean for cosine scores additionally reported',selection='Dev EER, then MinDCF, then fewer updates; common and fusion-specific checkpoints')
        p=self.dest/'protocol.json'
        if p.exists():require(readj(p)==self.cfg,'Protocol changed: use a new output folder')
        else:writej(p,self.cfg)
        print('Final experiments:',self.dest,'device:',self.device,flush=True)

    def _check_metric(self,s,y,r,name):
        m=self.a.metrics(s,y);q=r[r.method==name]
        require(len(q)==1,f'Missing/duplicate old result {name}')
        require(abs(m['eer_pct']-float(q.eer_pct.iloc[0]))<.02 and abs(m['minDCF']-float(q.minDCF.iloc[0]))<.002,f'Reproduction mismatch {name}: {m}')
        return m

    def _finished(self,stem,files):
        p=self.dest/f'{stem}_done.json'
        if not p.exists():return False
        require(readj(p).get('version')==VERSION,'Completion version mismatch')
        require(all((self.dest/f'{stem}_{q}').is_file() for q in files),'Incomplete completed run '+stem)
        return True

    def _finish(self,stem,df,meta):
        csv(self.dest/f'{stem}_eval.csv',df);writej(self.dest/f'{stem}_done.json',dict(version=VERSION,**meta));return df

    def _metric_rows(self,scores,y):
        return pd.DataFrame([dict(method=k,**self.a.metrics(s,y)) for k,s in scores.items()])

    def _loss_stem(self,method,slug,feat):return f'{TAGS[method]}_{method}_{slug}_{feat}'

    def _old_scores(self,method,slug,feat,d,e):
        stem=self._loss_stem(method,slug,feat)
        require((self.old/f'{stem}_done.json').is_file(),'Complete earlier experiment: '+stem)
        sel=readj(self.old/f'{stem}_selected.json')
        table=pd.read_csv(self.old/f'{stem}_eval.csv')
        with np.load(self.old/f'{stem}_dev_scores.npz',allow_pickle=False) as f:
            require(np.array_equal(f['labels'],d['vy']),'Dev labels differ '+stem)
            require(np.array_equal(f['utt_ids'][f['enroll_idx']],d['iv'][d['vi']]) and np.array_equal(f['utt_ids'][f['test_idx']],d['iv'][d['vj']]),'Dev trial IDs differ '+stem)
            vs={k:f[k].astype(np.float64) for k in sel}
        with np.load(self.old/f'{stem}_scores.npz',allow_pickle=False) as f:
            require(np.array_equal(f['labels'],e['y']),'Eval labels differ '+stem)
            require(np.array_equal(f['utt_ids'][f['enroll_idx']],e['ids'][e['i']]) and np.array_equal(f['utt_ids'][f['test_idx']],e['ids'][e['j']]),'Eval trial IDs differ '+stem)
            es={k:f[k].astype(np.float64) for k in sel}
        for k in sel:
            require(np.allclose(scale_fit(vs[k]),sel[k]['score_scale'],atol=1e-8,rtol=1e-6),'Stored scale differs '+stem)
            self._check_metric(es[k],e['y'],table,k)
        return es,{k:scale_fit(v) for k,v in vs.items()}

    def _full_base(self,slug,feat,d,e,include_nplda=False):
        # Read precomputed Dev scale for original SupCon: no fallback adapter training.
        stem=self._loss_stem('Triplet',slug,feat)
        refs=readj(self.old/f'{stem}_reference_scales.json')
        for k,src in [('LDA',d['ls']),('PLDA',d['ps'])]:
            require(np.allclose(scale_fit(src),refs[k],rtol=1e-6,atol=1e-8),'Classical scale differs '+k)
        raw={'baseline':e['old'][0],'LDA':e['ls'],'PLDA':e['ps'],'original_SupCon':e['old'][2]}
        scales={k:refs[k] for k in ('LDA','PLDA','original_SupCon')}
        for method in ('Triplet','SupCon')+ (('NPLDA',) if include_nplda else ()):
            x,v=self._old_scores(method,slug,feat,d,e);raw.update(x);scales.update(v)
        return raw,scales

    def _fusion_one(self,tag,enc,slug,feat):
        stem=f'{tag}_{slug}_{feat}'
        if self._finished(stem,['eval.csv','scales.json']):print('SKIP',stem,flush=True);return pd.read_csv(self.dest/f'{stem}_eval.csv')
        d=self.n.dev(slug,feat);e=self.n.evaluation(enc,slug,feat)
        raw,scales=self._full_base(slug,feat,d,e,include_nplda=(tag=='AG'))
        norm={k:z(raw[k],v) for k,v in scales.items()}
        def avg(*keys):return np.mean([norm[k] for k in keys],axis=0)
        scores=dict(raw);scores['LDA+PLDA_z50']=avg('LDA','PLDA')
        for sup in ('original_SupCon','SupCon','Triplet'):
            scores['LDA+'+sup+'_direct']=.5*(raw['LDA']+raw[sup])
            scores['LDA+'+sup+'_z50']=avg('LDA',sup)
            scores['PLDA+'+sup+'_z50']=avg('PLDA',sup)
            scores['LDA+PLDA+'+sup+'_z_equal']=avg('LDA','PLDA',sup)
        if tag=='AE':
            for sup in ('original_SupCon','SupCon'):
                scores[sup+'+Triplet_direct']=.5*(raw[sup]+raw['Triplet'])
                scores[sup+'+Triplet_z50']=avg(sup,'Triplet')
                scores['LDA+'+sup+'+Triplet_z_equal']=avg('LDA',sup,'Triplet')
        elif tag=='AF':
            for sup in ('original_SupCon','SupCon'):
                scores['LDA+PLDA+'+sup+'+Triplet_z_equal']=avg('LDA','PLDA',sup,'Triplet')
        elif tag=='AG':
            for p in ('NPLDA','NPLDA_DCF_selected'):
                scores['LDA+'+p+'_z50']=avg('LDA',p)
                for sup in ('Triplet','original_SupCon','SupCon'):
                    scores['LDA+'+p+'+'+sup+'_z_equal']=avg('LDA',p,sup)
        else:raise ValueError(tag)
        writej(self.dest/f'{stem}_scales.json',dict(scales=scales,weights='equal',old_source=str(self.old)))
        result=self._metric_rows(scores,e['y']);print(stem,'\n',result.round(5).to_string(index=False),flush=True)
        # Save reproducible metrics and scales; component trial scores already stored in v5.
        return self._finish(stem,result,dict(encoder=enc,feature=feat))

    def _few_data(self,slug,feat,rec,d):
        n=int(rec['speakers']);seed=int(rec['subset_seed']);ix=np.isin(d['yt'],rec['speaker_ids']);x,y=d['xt'][ix],d['yt'][ix]
        require(len(x)==int(rec['utterances']) and set(y)==set(rec['speaker_ids']) and len(set(y))==n and not(set(y)&set(d['yv'])),'Few subset differs from F')
        suffix=f'{slug}_{feat}_n{n}_s{seed}';cs=f'O_few_classical_{suffix}';ps=f'P_few_adapter_{suffix}'
        for s in (cs,ps):require((self.fewdir/f'{s}_complete.json').is_file(),'Complete old O/P: '+s)
        inf=readj(self.fewdir/f'{cs}_selected.json'); pi=readj(self.fewdir/f'{ps}_selected.json')
        require(pi['subset']==rec and pi['classical_source']==cs,'P subset/source mismatch')
        with np.load(self.fewdir/f'{cs}_models.npz',allow_pickle=False) as f:m={k:f[k] for k in f.files}
        with np.load(self.fewdir/f'{cs}_dev_scores.npz',allow_pickle=False) as f:
            require(np.array_equal(f['labels'],d['vy']),'Few Dev labels mismatch');vl,vp=f['LDA'],f['PLDA']
        # Verify old Dev trial order via recomputation, using the stored model only.
        p={k[5:]:v for k,v in m.items() if k.startswith('plda_')}
        a=self.a
        require(np.allclose(a.cosine((d['xv']-m['lda_mu'])@m['lda_w'],d['vi'],d['vj']),vl,atol=2e-6,rtol=1e-6),'Few Dev LDA scores mismatch')
        require(np.allclose(a.plda_score(p,d['xv'],d['vi'],d['vj']),vp,atol=2e-5,rtol=1e-6),'Few Dev PLDA scores mismatch')
        old=pd.read_csv(self.fewdir/f'{ps}_eval.csv')
        return x,y,m,p,vl,vp,old,pi,inf

    def _trajectory(self,method,cfg,x,y,d,vl,vp):
        self.loss.seed_all(SEED);b=self.b;a=self.a;dev=self.device
        ds=b.EmbeddingDataset(b.l2(x),y)
        loader=DataLoader(ds,batch_sampler=b.PKBatchSampler(ds.y.numpy(),8,4,100,seed=SEED),num_workers=0)
        model=b.fresh_model().to(dev);obj=self.loss.Objective(method,cfg,len(ds.label_to_id),b).to(dev)
        params=list(model.parameters())+list(obj.parameters());opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
        sl,sp=scale_fit(vl),scale_fit(vp);rows=[];states={};scores={}
        def obs(step,stats):
            s=a.cosine(b.transform(model,b.l2(d['xv'])),d['vi'],d['vj']);sc=scale_fit(s)
            states[step]=dict(model=snapshot(model),head=snapshot(obj));scores[step]=s
            for name,v in self._few_combos(s,vl,vp,sc,sl,sp).items():
                rows.append(dict(step=step,method=name,**stats,**a.metrics(v,d['vy'])))
        obs(0,dict(loss=None,objective=None,identity=None));done=0;count=0;sums=np.zeros(3)
        while done<STEPS[-1]:
            for u,v in loader:
                model.train();obj.train();u=u.to(dev);v=v.to(dev);out=model(u)
                l,_=obj(out,v);q=F.mse_loss(out,u);loss=l+.05*q
                require(bool(torch.isfinite(loss)),'Nonfinite '+method+' loss')
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,5.);opt.step()
                done+=1;count+=1;sums += [loss.item(),l.item(),q.item()]
                if done in STEPS:
                    obs(done,dict(zip(('loss','objective','identity'),(sums/count).tolist())));count=0;sums[:]=0
                if done>=STEPS[-1]:break
        require(set(states)==set(STEPS),'Missing checkpoints')
        return pd.DataFrame(rows),states,scores

    @staticmethod
    def _few_combos(s,l,p,sa,sl,sp):
        za,zl,zp=z(s,sa),z(l,sl),z(p,sp)
        return dict(Adapter=s,LDA_Adapter_raw50=.5*(l+s),LDA_Adapter_z50=.5*(zl+za),PLDA_Adapter_z50=.5*(zp+za),LDA_Adapter_PLDA_z_equal=(zl+za+zp)/3)

    def _few_one(self,method,enc,slug,feat,rec):
        n=int(rec['speakers']);seed=int(rec['subset_seed']);stem=f'{FEW[method]}_{method}_{slug}_{feat}_n{n}_s{seed}'
        required=['eval.csv','models.pt','dev_scores.npz','dev_curve.csv','selected.json']
        if self._finished(stem,required):print('SKIP',stem,flush=True);return pd.read_csv(self.dest/f'{stem}_eval.csv')
        d=self.n.dev(slug,feat);x,y,m,p,vl,vp,old,pi,inf=self._few_data(slug,feat,rec,d)
        cfg=readj(self.old/f'{self._loss_stem(method,slug,feat)}_selected.json')[method]['config']
        require(cfg in self.loss.GRID[method],'Previous objective config not recognized')
        curve,states,sv=self._trajectory(method,cfg,x,y,d,vl,vp)
        chosen={}
        for name,g in curve.groupby('method'):
            r=g.sort_values(['eer_pct','minDCF','step'],kind='stable').iloc[0]
            chosen[name]=dict(step=int(r.step),dev_eer=float(r.eer_pct),dev_minDCF=float(r.minDCF))
        common=chosen['Adapter']['step'];needed=sorted({FIXED_STEP,common}|{v['step'] for v in chosen.values()})
        sl,sp=scale_fit(vl),scale_fit(vp)
        writej(self.dest/f'{stem}_selected.json',dict(subset=rec,objective=method,config=cfg,fit_seed=SEED,common_step=common,per_method=chosen,scales=dict(LDA=sl,PLDA=sp,Adapter={str(k):scale_fit(sv[k]) for k in needed}),supcon_reference_step=pi['common_adapter_step'],extra_validation_speakers=len(set(d['yv']))))
        csv(self.dest/f'{stem}_dev_curve.csv',curve)
        pt(self.dest/f'{stem}_models.pt',dict(checkpoints={k:states[k] for k in needed},config=cfg))
        npz(self.dest/f'{stem}_dev_scores.npz',labels=d['vy'],utt_ids=d['iv'],enroll_idx=d['vi'],test_idx=d['vj'],LDA=vl,PLDA=vp,**{f'Adapter_step{k}':sv[k] for k in needed})
        # Only now score Eval, with every choice and scale frozen.
        e=self.n.evaluation(enc,slug,feat);a=self.a
        le=a.cosine((e['xe']-m['lda_mu'])@m['lda_w'],e['i'],e['j']);pe=a.plda_score(p,e['xe'],e['i'],e['j'])
        scores={'baseline':e['old'][0],'LDA':le,'PLDA':pe,'LDA_PLDA_z50':.5*(z(le,sl)+z(pe,sp))}
        for k,s in scores.items():self._check_metric(s,e['y'],old,k)
        ev={}
        for k in needed:
            mod=self.b.fresh_model(states[k]['model']).to(self.device)
            s=a.cosine(self.b.transform(mod,self.b.l2(e['xe'])),e['i'],e['j'])
            ev[k]=self._few_combos(s,le,pe,scale_fit(sv[k]),sl,sp);del mod
        for name in chosen:
            scores[name+'_900']=ev[FIXED_STEP][name];scores[name+'_common_early']=ev[common][name];scores[name+'_early']=ev[chosen[name]['step']][name]
        df=self._metric_rows(scores,e['y'])
        # Matched P reference, including its fusion-specific checkpoints; names aligned.
        compare=['Adapter_early']+[f'{k}_{s}' for k in chosen if k!='Adapter' for s in ('common_early','early')]
        oldref=old[old.method.isin(compare)].copy();require(len(oldref)==len(compare),'Missing matched SupCon P metrics')
        oldref.loc[oldref.method=='Adapter_early','method']='Adapter_common_early'
        oldref['method']='SupCon_'+oldref['method'];df=pd.concat([df,oldref[['method','eer_pct','minDCF']]],ignore_index=True)
        print(stem,'step',common,'\n',df[df.method.str.endswith('common_early')].round(5).to_string(index=False),flush=True)
        return self._finish(stem,df,dict(encoder=enc,feature=feat,speakers=n,subset_seed=seed,objective=method))

    def few(self,method,conditions=None):
        require(method in FEW,'Unknown few objective');tag=FEW[method];rows=[];errors=[]
        allowed={(s,f) for _,f,s in self.conditions};use=set(conditions) if conditions is not None else allowed
        require(use<=allowed,'Unknown condition filter')
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.conditions:
                for rec in self.subsets:
                    n=int(rec['speakers']);seed=int(rec['subset_seed']);stem=f'{tag}_{method}_{slug}_{feat}_n{n}_s{seed}'
                    try:
                        if (slug,feat) in use:r=self._few_one(method,enc,slug,feat,rec)
                        elif self._finished(stem,['eval.csv','models.pt','dev_scores.npz','dev_curve.csv','selected.json']):r=pd.read_csv(self.dest/f'{stem}_eval.csv')
                        else:continue
                        rows.append(r.assign(objective=method,encoder=enc,feature=feat,speakers=n,subset_seed=seed,utterances=int(rec['utterances'])))
                    except Exception as exc:
                        traceback.print_exc();errors.append(dict(encoder=enc,feature=feat,speakers=n,subset_seed=seed,error=repr(exc)))
        csv(self.dest/f'{tag}_errors.csv',pd.DataFrame(errors,columns=['encoder','feature','speakers','subset_seed','error']))
        require(bool(rows),'No completed few runs: '+tag)
        df=pd.concat(rows,ignore_index=True);csv(self.dest/f'{tag}_runs.csv',df)
        tab=df.groupby(['objective','encoder','feature','speakers','method'],as_index=False).agg(runs=('eer_pct','size'),eer_mean=('eer_pct','mean'),eer_std=('eer_pct','std'),minDCF_mean=('minDCF','mean'),minDCF_std=('minDCF','std'));csv(self.dest/f'{tag}_summary.csv',tab)
        mac=df.groupby(['objective','speakers','method'],as_index=False).agg(runs=('eer_pct','size'),eer_mean=('eer_pct','mean'),minDCF_mean=('minDCF','mean'));csv(self.dest/f'{tag}_macro_all6.csv',mac[mac.runs==18])
        print(tag,'completed',len(rows),'/54; errors:',errors,flush=True);return tab

    def _fusion(self,tag):
        rows=[];errors=[]
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.conditions:
                try:rows.append(self._fusion_one(tag,enc,slug,feat).assign(encoder=enc,feature=feat))
                except Exception as exc:
                    traceback.print_exc();errors.append(dict(encoder=enc,feature=feat,error=repr(exc)))
        csv(self.dest/f'{tag}_errors.csv',pd.DataFrame(errors,columns=['encoder','feature','error']));require(bool(rows),'No completed runs '+tag)
        df=pd.concat(rows,ignore_index=True);csv(self.dest/f'{tag}_all6_eval.csv',df)
        mac=df.groupby('method',as_index=False).agg(n=('eer_pct','size'),eer_pct=('eer_pct','mean'),minDCF=('minDCF','mean'));csv(self.dest/f'{tag}_macro_all6.csv',mac[mac.n==6]);print(tag,'completed',len(rows),'/6; errors:',errors,flush=True);return df

    def supcon_triplet(self):return self._fusion('AE')
    def four_way(self):return self._fusion('AF')
    def nplda_triplet(self):return self._fusion('AG')

    def report(self):
        full=[];few=[];status=[]
        for tag in ('AC','AD','AE','AF','AG'):
            isfew=tag in ('AC','AD');f=self.dest/f'{tag}_{"runs" if isfew else "all6_eval"}.csv'
            n=0
            if f.is_file():
                df=pd.read_csv(f);keys=['encoder','feature']+(['speakers','subset_seed'] if isfew else []);n=df[keys].drop_duplicates().shape[0]
                (few if isfew else full).append(df.assign(experiment=tag))
            status.append(dict(experiment=tag,completed=n,expected=54 if isfew else 6))
        csv(self.dest/'completion.csv',pd.DataFrame(status))
        if full:csv(self.dest/'AC_AG_full_eval.csv',pd.concat(full,ignore_index=True))
        if few:csv(self.dest/'AC_AG_few_eval.csv',pd.concat(few,ignore_index=True))
        out=Path('/content/SITW_FINAL_METRIC_RESULTS_20261129.zip')
        if not out.parent.is_dir():out=self.dest/out.name
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(self.dest.iterdir()):
                if f.suffix in ('.csv','.json'):zf.write(f,f.name)
        print(pd.DataFrame(status).to_string(index=False),flush=True);return out
