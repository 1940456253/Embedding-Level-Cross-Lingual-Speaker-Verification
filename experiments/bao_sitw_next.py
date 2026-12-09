"""Follow-up to bao_sitw_audit.py and bao_sitw_combinations.py.
All configuration choices use Dev; Eval is only scored after selection.
Existing experiment files are read-only. No audio or encoder inference.
"""
from pathlib import Path
import json, random, zipfile
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

EPOCHS={('ecapa','mfcc'):4,('ecapa','fbank'):9,('res2net','mfcc'):8,
        ('res2net','fbank'):4,('xvector','mfcc'):7,('xvector','fbank'):9}
GRID=[(d,r) for d in (16,32,48) for r in (.01,.05,.1)]
SEEDS=(1234,2027,3407)


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def dump(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')


def state(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}


def scale_fit(s):
    s=np.asarray(s,dtype=np.float64)
    mu,sd=float(s.mean()),float(s.std())
    require(np.isfinite(mu) and np.isfinite(sd) and sd>1e-12,'Degenerate Dev score scale')
    return mu,sd


def scale(s,p): return (np.asarray(s,dtype=np.float64)-p[0])/p[1]


class GLUAdapter(nn.Module):
    """Shetty 2025 Fig.1(a) core; 192 hidden chosen for parameter matching.
    Dropout added before last linear for matched training regularization.
    residual=True is OUR variant, not Shetty's published adapter.
    """
    def __init__(self,residual=False,dim=192,hidden=192):
        super().__init__(); self.residual=residual
        self.fc1=nn.Linear(dim,hidden)
        self.ln=nn.LayerNorm(hidden)
        self.value=nn.Linear(hidden,hidden); self.gate=nn.Linear(hidden,hidden)
        self.drop=nn.Dropout(.40); self.fc2=nn.Linear(hidden,dim)
        if residual:
            nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
            self.alpha=nn.Parameter(torch.tensor(.1,dtype=torch.float32))
    def forward(self,x):
        z=self.ln(F.relu(self.fc1(x)))
        z=self.fc2(self.drop(self.value(z)*torch.sigmoid(self.gate(z))))
        return x+self.alpha*z if self.residual else z


class NextExperiments:
    def __init__(self,root,out,audit,base,device=None):
        self.root=Path(root); self.out=Path(out); self.a=audit; self.b=base
        self.dest=self.out/'combinations_v2'; self.dest.mkdir(parents=True,exist_ok=True)
        self.prev=self.out/'combinations_v1'
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.set_num_threads(2)
        if self.device.type=='cuda':
            torch.backends.cuda.matmul.allow_tf32=True
            torch.backends.cudnn.allow_tf32=True
            torch.set_float32_matmul_precision('high')
        else: torch.set_float32_matmul_precision('highest')
        self.conditions=base.CONDITIONS
        self.valroot=self.root/'exp'/'speaker50_wide384_finetune_afsc_duration'
        self.ec=self.root/audit.ECAPA/'cache'/audit.MODE
        require((self.out/'all6_backend_eval.csv').is_file(),'Previous all-6 backend results required')
        require((self.prev/'A_all6_eval.csv').is_file(),'Previous combination A results required')
        self._dev={}; self._eval={}; self._val_scores={}
        print('Device:',self.device,'Output:',self.dest,flush=True)

    def dev(self,slug,feat):
        key=(slug,feat)
        if key in self._dev:return self._dev[key]
        a=self.a
        if slug=='ecapa':
            c=self.valroot/'cache'
            xt,yt,it=a.load_dev_cache(c/f'{feat}_train_embeddings.npz')
            xv,yv,iv=a.load_dev_cache(c/f'{feat}_eval_embeddings.npz')
            xa,ya,ia=a.load_dev_cache(self.ec/f'pretrained_{feat}_all_dev_embeddings.npz')
            lookup=dict(zip(ia,ya))
            require(all(lookup.get(u)==s for u,s in zip(np.r_[it,iv],np.r_[yt,yv])),'Dev final IDs mismatch')
        else:
            c=self.root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/'cache'
            xt,yt,it=a.load_dev_cache(c/f'{feat}_train_fixed_30s_end_aligned_chunk_mean.npz')
            xv,yv,iv=a.load_dev_cache(c/f'{feat}_eval_fixed_30s_end_aligned_chunk_mean.npz')
            with np.load(self.root/a.OTHER/slug/'cache'/f'{feat}_dev_fixed_30s_chunk_mean.npz',allow_pickle=True) as f:
                xa=f['embeddings'].astype(np.float64); ya=f['labels_or_ids'].astype(str)
        require((xt.shape,xv.shape,xa.shape)==((992,192),(354,192),(1958,192)),'Dev embedding count mismatch')
        require((len(set(yt)),len(set(yv)),len(set(ya)))==(60,59,119) and not set(yt)&set(yv),'Dev split mismatch')
        require(set(ya)==set(yt)|set(yv),'Dev speaker IDs mismatch')
        require(all(np.isfinite(q).all() for q in (xt,xv,xa)),'Nonfinite embedding')
        if key!=('ecapa','fbank'):
            ref=self.dev('ecapa','fbank')
            require(dict(zip(it,yt))==dict(zip(ref['it'],ref['yt'])) and dict(zip(iv,yv))==dict(zip(ref['iv'],ref['yv'])) and Counter(ya)==Counter(ref['ya']),'Dev labels differ from reference')
        vi,vj,vy=a.controlled_pairs(yv)
        require((int(vy.sum()),len(vy)-int(vy.sum()))==(885,6871),'Dev pairs mismatch')
        bas=a.cosine(xv,vi,vj)
        sel=json.loads((self.out/('backend_selected.json' if key==('ecapa','fbank') else f'{slug}_{feat}_backend_selected.json')).read_text())
        mu,w=a.fit_lda(xt,yt,sel['LDA']['reg'])
        p=a.plda_fit(xt,yt,sel['PLDA']['dim'],sel['PLDA']['reg'],iters=30)
        ls=a.cosine((xv-mu)@w,vi,vj); ps=a.plda_score(p,xv,vi,vj)
        for n,s in [('LDA',ls),('PLDA',ps)]:
            require(abs(a.metrics(s,vy)['eer_pct']-sel[n]['dev_eer_pct'])<.02,f'Dev {n} mismatch')
        with np.load(self.out/f'{slug}_{feat}_backend_models.npz',allow_pickle=False) as f:
            ma,wa=f['lda_mu'],f['lda_w']
        ma2,wa2=a.fit_lda(xa,ya,sel['LDA']['reg'])
        require(np.allclose(ma,ma2,atol=1e-9) and np.allclose(wa,wa2,atol=1e-7,rtol=1e-6),'Final LDA mismatch')
        xn=self.b.l2(xt); vn=self.b.l2(xv)
        zs=a.cosine((vn-xn.mean(0))/np.maximum(xn.std(0),1e-5),vi,vj)
        d=dict(xt=xt,yt=yt,it=it,xv=xv,yv=yv,iv=iv,xa=xa,ya=ya,vi=vi,vj=vj,vy=vy,
               mu=mu,w=w,ma=ma,wa=wa,sel=sel,ls=ls,ps=ps,bas=bas,zs=zs,
               zt=self.b.l2((xt-mu)@w),zv=self.b.l2((xv-mu)@w),za=self.b.l2((xa-ma)@wa))
        self._dev[key]=d; return d

    def evaluation(self,enc,slug,feat):
        key=(slug,feat)
        if key in self._eval:return self._eval[key]
        d=self.dev(slug,feat); a=self.a
        if slug=='ecapa':
            with np.load(self.ec/f'pretrained_{feat}_sitw_eval_{a.MODE}.npz',allow_pickle=False) as f:
                xe=f['embs'].astype(np.float64); ids=f['utt_ids'].astype(str)
        else:
            with np.load(self.root/a.OTHER/slug/'cache'/f'{feat}_eval_fixed_30s_chunk_mean.npz',allow_pickle=True) as f:
                xe=f['embeddings'].astype(np.float64); ids=f['labels_or_ids'].astype(str)
        require(xe.shape==(2883,192) and len(set(ids))==2883 and np.isfinite(xe).all(),'Eval embedding mismatch')
        with np.load(self.out/f'{slug}_{feat}_backend_scores.npz',allow_pickle=False) as f:
            oldids=f['utt_ids'].astype(str); ii=f['enroll_idx']; jj=f['test_idx']; y=f['labels']; ls=f['lda_scores']; ps=f['plda_scores']
        require(set(ids)==set(oldids),'Eval IDs mismatch'); ix={u:k for k,u in enumerate(ids)}
        i=np.array([ix[u] for u in oldids[ii]]); j=np.array([ix[u] for u in oldids[jj]])
        yy,old,_=a.read_scores(self.root,enc,feat); a.official_counts(y)
        require(np.array_equal(y,yy),'Official labels mismatch')
        require(np.allclose(a.cosine(xe,i,j),old[0],atol=2e-6,rtol=0),'Official trial order mismatch')
        ze=self.b.l2((xe-d['ma'])@d['wa'])
        require(np.allclose(a.cosine(ze,i,j),ls,atol=2e-6,rtol=0),'Saved LDA mismatch')
        e=dict(xe=xe,ze=ze,ids=ids,i=i,j=j,y=y,old=old,ls=ls,ps=ps)
        self._eval[key]=e; return e

    def original_dev_scores(self,slug,feat):
        key=(slug,feat)
        if key in self._val_scores:return self._val_scores[key]
        d=self.dev(slug,feat); ep=EPOCHS[key]
        if slug=='ecapa':
            p=self.valroot/f'{feat}_wide384_drop040'/'wide_h384_drop040'/'seed_1234'/'scores_all_epochs.npz'
        else:
            p=self.root/'exp'/f'speaker50_{slug}_epoch_selection_test_aligned_30s'/feat/'adapter_once_10_epochs'/'scores_all_epochs.npz'
        if p.is_file():
            with np.load(p,allow_pickle=False) as f:
                es=f['epochs']; mat=f['adapter_score_matrix']; labels=f['labels']
            require(np.array_equal(labels,d['vy']) and mat.shape==(len(es),len(labels)),'Original Dev score shape/label mismatch')
            require(np.allclose(mat[np.where(es==0)[0][0]],d['bas'],atol=2e-5,rtol=0),'Original Dev trial ordering mismatch')
            s=mat[np.where(es==ep)[0][0]].astype(np.float64); src=str(p)
        else:
            # Only if the stored Dev score trajectory is absent. Reproduce original settings.
            cp=p.parent/f'adapter_epoch_{ep:02d}.pt'
            if cp.is_file():
                raw=self.b.load_pt(cp); model=self.b.fresh_model(raw.get('state_dict',raw)).to(self.device); src=str(cp)
            else:
                model,h=self.b.train(d['xt'],d['yt'],ep,1234,self.device)
                torch.save(state(model),self.dest/f'original_dev_retrained_{slug}_{feat}.pt')
                pd.DataFrame(h).to_csv(self.dest/f'original_dev_retrained_{slug}_{feat}.csv',index=False)
                src='retrained_same_seed_and_epoch'
            s=self.a.cosine(self.b.transform(model,self.b.l2(d['xv'])),d['vi'],d['vj'])
        require(np.isfinite(s).all(),'Original Dev scores not finite')
        dump(self.dest/f'original_dev_score_source_{slug}_{feat}.json',dict(source=src,epoch=ep,seed=1234,metrics=self.a.metrics(s,d['vy'])))
        self._val_scores[key]=s; return s

    def save(self,name,scores,e):
        a=self.a
        df=pd.DataFrame([dict(method=k,**a.metrics(v,e['y'])) for k,v in scores.items()])
        new={k:v for k,v in scores.items() if k not in ('LDA','PLDA','Adapter','LDA_Adapter_50_50')}
        np.savez_compressed(self.dest/f'{name}_scores.npz',labels=e['y'],utt_ids=e['ids'],enroll_idx=e['i'],test_idx=e['j'],**new)
        df.to_csv(self.dest/f'{name}_eval.csv',index=False)
        print(name,'\n'+df.round(5).to_string(index=False),flush=True); return df

    def all6(self,name,fn):
        rows=[]; errors=[]
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.conditions:
                stem=f'{name}_{slug}_{feat}'
                try:
                    done=self.dest/f'{stem}_eval.csv'; score=self.dest/f'{stem}_scores.npz'
                    if done.is_file() and score.is_file():
                        print('SKIP',stem,flush=True); r=pd.read_csv(done)
                    else:r=fn(stem,enc,slug,feat)
                    rows.append(r.assign(encoder=enc,feature=feat))
                except Exception as ex:
                    import traceback
                    traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,error=repr(ex)))
        pd.DataFrame(errors,columns=['encoder','feature','error']).to_csv(self.dest/f'{name}_errors.csv',index=False)
        if not rows:raise RuntimeError(f'All {name} conditions failed: {errors}')
        r=pd.concat(rows,ignore_index=True)[['encoder','feature','method','eer_pct','minDCF']]
        r.to_csv(self.dest/f'{name}_all6_eval.csv',index=False)
        print('Completed',len(rows),'/6; errors:',errors,flush=True); return r

    def _fusion(self,name,with_adapter):
        def one(stem,enc,slug,feat):
            d=self.dev(slug,feat); a=self.a
            x=d['ps']; y=self.original_dev_scores(slug,feat) if with_adapter else d['ls']
            sx,sy=scale_fit(x),scale_fit(y); u,v=scale(x,sx),scale(y,sy)
            # Fixed 50:50 and optional Dev-only weight sweep (PLDA weight).
            rows=[dict(plda_weight=float(w),**a.metrics(w*u+(1-w)*v,d['vy'])) for w in np.linspace(0,1,11)]
            tab=pd.DataFrame(rows); tab.to_csv(self.dest/f'{stem}_dev_weights.csv',index=False)
            r=tab.assign(tie=(tab.plda_weight-.5).abs()).sort_values(['eer_pct','minDCF','tie','plda_weight']).iloc[0]; w=float(r.plda_weight)
            dump(self.dest/f'{stem}_selected.json',dict(plda_scale=sx,other_scale=sy,plda_weight=w,selection='Dev EER then MinDCF; fixed 0.5 also reported'))
            e=self.evaluation(enc,slug,feat); u=scale(e['ps'],sx); v=scale(e['old'][2] if with_adapter else e['ls'],sy)
            label='PLDA_Adapter' if with_adapter else 'LDA_PLDA'
            scores={'LDA':e['ls'],'PLDA':e['ps'],'Adapter':e['old'][2],
                    'LDA_Adapter_50_50':.5*(e['ls']+e['old'][2]),label+'_z50':.5*(u+v),label+'_dev_weight':w*u+(1-w)*v}
            return self.save(stem,scores,e)
        return self.all6(name,one)

    def lda_plda_fusion(self):return self._fusion('G_LDA_PLDA_fusion',False)
    def plda_adapter_fusion(self):return self._fusion('H_PLDA_Adapter_fusion',True)

    def lda_plda_all6(self):
        def one(stem,enc,slug,feat):
            a=self.a; d=self.dev(slug,feat)
            rows=[]
            for dim,reg in GRID:
                p=a.plda_fit(d['zt'],d['yt'],dim,reg,iters=30)
                rows.append(dict(dim=dim,reg=reg,**a.metrics(a.plda_score(p,d['zv'],d['vi'],d['vj']),d['vy'])))
            t=pd.DataFrame(rows); t.to_csv(self.dest/f'{stem}_dev_selection.csv',index=False)
            r=t.sort_values(['eer_pct','minDCF','dim','reg']).iloc[0]; dim,reg=int(r.dim),float(r.reg)
            dump(self.dest/f'{stem}_selected.json',dict(dim=dim,reg=reg,dev_eer_pct=float(r.eer_pct)))
            e=self.evaluation(enc,slug,feat)
            p=a.plda_fit(d['za'],d['ya'],dim,reg,iters=30); s=a.plda_score(p,e['ze'],e['i'],e['j'])
            np.savez_compressed(self.dest/f'{stem}_model.npz',**p)
            return self.save(stem,{'LDA':e['ls'],'PLDA':e['ps'],'LDA_Adapter_50_50':.5*(e['ls']+e['old'][2]),'LDA_then_PLDA':s},e)
        # Reuse D when available; verify exact score/label order rather than refit.
        def reuse(stem,enc,slug,feat):
            p=self.prev/'D_LDA_PLDA_scores.npz'
            if (slug,feat)!=('ecapa','fbank') or not p.is_file():return one(stem,enc,slug,feat)
            e=self.evaluation(enc,slug,feat)
            with np.load(p,allow_pickle=False) as f:
                require(np.array_equal(f['labels'],e['y']) and np.array_equal(f['utt_ids'][f['enroll_idx']],e['ids'][e['i']]) and np.array_equal(f['utt_ids'][f['test_idx']],e['ids'][e['j']]),'D trial mismatch')
                s=f['D_LDA_PLDA']
            dump(self.dest/f'{stem}_selected.json',dict(reused=str(p),original=json.loads((self.prev/'D_LDA_PLDA_selected.json').read_text())))
            return self.save(stem,{'LDA':e['ls'],'PLDA':e['ps'],'LDA_Adapter_50_50':.5*(e['ls']+e['old'][2]),'LDA_then_PLDA':s},e)
        return self.all6('I_LDA_then_PLDA',reuse)

    def trajectory(self,x,y,make,seed,updates,observe=None):
        # Same PK sampler, optimizer, objective, and gradient clipping as original.
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        ds=self.b.EmbeddingDataset(self.b.l2(x),y)
        loader=DataLoader(ds,batch_sampler=self.b.PKBatchSampler(ds.y.numpy(),8,4,100,seed=seed),num_workers=0)
        m=make().to(self.device); opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
        steps=sorted(set(int(k) for k in updates)); require(steps and steps[0]>=0,'Invalid steps')
        stop=steps[-1]; done=0; sums=np.zeros(3); count=0
        if 0 in steps and observe:observe(0,m,dict(loss=None,supcon=None,identity=None))
        while done<stop:
            m.train()
            for u,v in loader:
                m.train(); u=u.to(self.device); v=v.to(self.device); z=m(u)
                l=self.b.supcon_loss(z,v,.07); q=F.mse_loss(z,u); loss=l+.05*q
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
                done+=1;count+=1;sums += [loss.item(),l.item(),q.item()]
                if done in steps:
                    if observe:observe(done,m,dict(zip(('loss','supcon','identity'),(sums/count).tolist())))
                    sums[:]=0;count=0
                if done>=stop:break
        return m

    def few_speakers(self):
        """Same F speaker subsets; fixed 900 updates vs Dev-selected early stop.
        59 independent Dev validation speakers are additional data, not counted in n.
        No Eval is used to select an update count. No setting sweep for LDA/PLDA here.
        """
        a=self.a; d=self.dev('ecapa','fbank'); e=self.evaluation('ECAPA-TDNN','ecapa','fbank')
        subsets=json.loads((self.prev/'F_subsets.json').read_text()); require(len(subsets)==9,'Expected nine F subsets')
        results=[]
        with threadpool_limits(limits=2):
            for rec in subsets:
                seed,n=int(rec['subset_seed']),int(rec['speakers']); stem=f'J_seed{seed}_n{n}'
                path=self.dest/f'{stem}_eval.csv'
                if path.is_file() and (self.dest/f'{stem}_models.pt').is_file():
                    results.append(pd.read_csv(path)); print('SKIP',stem); continue
                ix=np.isin(d['yt'],rec['speaker_ids']); x=d['xt'][ix]; y=d['yt'][ix]
                require(len(x)==rec['utterances'] and len(set(y))==n,'F subset mismatch')
                mu,w=a.fit_lda(x,y,d['sel']['LDA']['reg']); lv=a.cosine((d['xv']-mu)@w,d['vi'],d['vj'])
                le=a.cosine((e['xe']-mu)@w,e['i'],e['j'])
                dim=min(d['sel']['PLDA']['dim'],n-1); p=a.plda_fit(x,y,dim,d['sel']['PLDA']['reg'],iters=30)
                pe=a.plda_score(p,e['xe'],e['i'],e['j'])
                rows=[]; states={}
                def obs(step,m,stats):
                    s=a.cosine(self.b.transform(m,self.b.l2(d['xv'])),d['vi'],d['vj']); states[step]=state(m)
                    am=a.metrics(s,d['vy']); fm=a.metrics(.5*(s+lv),d['vy'])
                    rows.append(dict(step=step,**stats,adapter_eer=am['eer_pct'],adapter_minDCF=am['minDCF'],fusion_eer=fm['eer_pct'],fusion_minDCF=fm['minDCF']))
                self.trajectory(x,y,self.b.fresh_model,1234,list(range(0,101,10))+list(range(200,1001,100)),obs)
                tab=pd.DataFrame(rows);tab.to_csv(self.dest/f'{stem}_dev_curve.csv',index=False)
                # Zero-update allowed: never force an overfit model if validation prefers no adaptation.
                sa=int(tab.sort_values(['adapter_eer','adapter_minDCF','step']).iloc[0].step)
                sf=int(tab.sort_values(['fusion_eer','fusion_minDCF','step']).iloc[0].step)
                def score(k):
                    m=self.b.fresh_model(states[k]).to(self.device)
                    return a.cosine(self.b.transform(m,self.b.l2(e['xe'])),e['i'],e['j'])
                fixed=score(900); early=score(sa); fus=score(sf)
                scores={'baseline':e['old'][0],'LDA':le,'PLDA':pe,'Adapter_900':fixed,'LDA_Adapter_900':.5*(le+fixed),'Adapter_early':early,'LDA_Adapter_early':.5*(le+fus)}
                torch.save(dict(fixed=states[900],adapter_early=states[sa],fusion_early=states[sf],adapter_step=sa,fusion_step=sf),self.dest/f'{stem}_models.pt')
                dump(self.dest/f'{stem}_selected.json',dict(subset=rec,adapter_step=sa,fusion_step=sf,extra_validation_speakers=59))
                df=pd.DataFrame([dict(subset_seed=seed,speakers=n,utterances=len(x),method=k,**a.metrics(v,e['y'])) for k,v in scores.items()])
                df.to_csv(path,index=False);results.append(df);print(stem,'selected',sa,sf,'\n',df.round(4).to_string(index=False),flush=True)
                del states
        df=pd.concat(results,ignore_index=True);df.to_csv(self.dest/'J_few_speakers_runs.csv',index=False)
        r=df.groupby(['speakers','method'])[['eer_pct','minDCF']].agg(['mean','std']).reset_index();r.columns=['speakers','method','eer_mean','eer_std','minDCF_mean','minDCF_std'];r.to_csv(self.dest/'J_few_speakers_summary.csv',index=False);return r

    def glu(self,residual=False):
        a=self.a; tag='L_residual_GLU' if residual else 'K_Shetty_GLU'
        def one(stem,enc,slug,feat):
            d=self.dev(slug,feat); seeds=SEEDS if slug=='ecapa' else (1234,)
            make=lambda:GLUAdapter(residual=residual)
            nparam=sum(p.numel() for p in make().parameters()); orig=sum(p.numel() for p in self.b.fresh_model().parameters())
            rows=[]; ss={}
            for seed in seeds:
                def obs(step,m,stats):
                    v=self.b.transform(m,self.b.l2(d['xv'])); s=a.cosine(v,d['vi'],d['vj']);ss.setdefault(step,[]).append(s)
                    r=dict(seed=seed,step=step,**stats,**a.metrics(s,d['vy']))
                    r['original_fusion_eer']=a.metrics(.5*(s+d['zs']),d['vy'])['eer_pct'];rows.append(r)
                    print(stem,'seed',seed,'step',step,'EER',round(r['eer_pct'],4),flush=True)
                self.trajectory(d['xt'],d['yt'],make,seed,list(range(0,1001,100)),obs)
            pd.DataFrame(rows).to_csv(self.dest/f'{stem}_dev_per_seed.csv',index=False)
            rs=[]
            for step,sl in sorted(ss.items()):
                s=np.mean(sl,axis=0); m=a.metrics(.5*(s+d['zs']),d['vy']); f=a.metrics(.5*(s+d['ls']),d['vy'])
                rs.append(dict(step=step,adapter_eer=a.metrics(s,d['vy'])['eer_pct'],original_fusion_eer=m['eer_pct'],original_fusion_minDCF=m['minDCF'],lda_fusion_eer=f['eer_pct'],lda_fusion_minDCF=f['minDCF']))
            tab=pd.DataFrame(rs);tab.to_csv(self.dest/f'{stem}_dev_selection.csv',index=False)
            # Match original epoch selection by zscore+adapter fusion; no Eval tuning.
            r=tab[tab.step>0].sort_values(['original_fusion_eer','step']).iloc[0]; step=int(r.step)
            dump(self.dest/f'{stem}_selected.json',dict(step=step,epochs=step//100,selection='original zscore+adapter fusion EER on Dev',seeds=list(seeds),final_seed=1234,hidden=192,dropout=.4,residual=residual,parameters=nparam,original_parameters=orig,architecture='Shetty Fig.1(a) core; added dropout; not G-IFT'))
            # Select one epoch count, then refit using all 119 Dev speakers.
            hist=[]
            m=self.trajectory(d['xa'],d['ya'],make,1234,list(range(100,step+1,100)),lambda k,m,s:hist.append(dict(step=k,**s)))
            torch.save(dict(state_dict=state(m),step=step,residual=residual,parameters=nparam),self.dest/f'{stem}_model.pt')
            pd.DataFrame(hist).to_csv(self.dest/f'{stem}_final_training.csv',index=False)
            e=self.evaluation(enc,slug,feat); s=a.cosine(self.b.transform(m,self.b.l2(e['xe'])),e['i'],e['j'])
            # Optional PLDA+GLU fusion uses scale from validation, not Eval.
            dp,dg=scale_fit(d['ps']),scale_fit(ss[step][0])
            dump(self.dest/f'{stem}_plda_glu_scale.json',dict(plda=dp,glu=dg,dev_seed=1234))
            scores={'Adapter':e['old'][2],'LDA':e['ls'],'PLDA':e['ps'],'LDA_Adapter_50_50':.5*(e['ls']+e['old'][2]),
                    'GLU':s,'Zscore_GLU_50_50':.5*(e['old'][1]+s),'LDA_GLU_50_50':.5*(e['ls']+s),'PLDA_GLU_z50':.5*(scale(e['ps'],dp)+scale(s,dg))}
            return self.save(stem,scores,e)
        return self.all6(tag,one)

    def report(self,full=False):
        p=Path('/content/SITW_NEXT_RESULTS_20261129'+('_FULL' if full else '')+'.zip')
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.dest.rglob('*')):
                if f.is_file() and (full or f.suffix in ('.csv','.json')):z.write(f,f.relative_to(self.dest))
        print('Saved:',p);return p
