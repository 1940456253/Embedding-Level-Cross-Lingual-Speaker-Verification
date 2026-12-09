"""SITW target-only loss comparison. Frozen encoders; same saved Dev split and Eval trials.
Requires prior bao_sitw_audit, bao_sitw_combinations, bao_sitw_next.
No settings selected on Eval. NPLDA is a target-only variant, not exact paper reproduction.
"""
from pathlib import Path
import json, random, zipfile, traceback
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits

SEEDS=(1234,2027,3407)
FINAL_SEED=1234
EPOCHS=10
GRID={
 'CE': [{'scale':s} for s in (1.,10.)],
 'AMSoftmax': [{'margin':m,'scale':30.} for m in (.1,.2,.3)],
 'AAMSoftmax': [{'margin':m,'scale':30.} for m in (.1,.2,.3)],
 'Triplet': [{'margin':m} for m in (.1,.3,.5)],
 'GE2E': [{'scale':10.}],
 'AngularProto': [{'scale':10.}],
 'LogisticAL': [{'scale':s} for s in (10.,20.)],
 'AlternatingCE': [{'scale':s} for s in (1.,10.)],
 'SupCon': [{'temperature':.07}],
 'NPLDA': [{'slope':s,'anchor':r} for s in (2.,10.) for r in (0.,.05)],
}
TAGS=dict(zip(GRID,('S','T','U','V','W','X','Y','Z','AA','AB')))

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def dump(path,d):
    path.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')

def state(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def scale_fit(x):
    v=(float(np.mean(x)),float(np.std(x)))
    require(np.isfinite(v).all() and v[1]>1e-12,'Degenerate Dev score scale')
    return v

def scaled(x,v): return (np.asarray(x,dtype=np.float64)-v[0])/v[1]

class Objective(nn.Module):
    def __init__(self,method,cfg,nclass,base):
        super().__init__(); self.method=method; self.cfg=cfg; self.base=base
        if method in ('CE','AlternatingCE'):
            self.head=nn.Linear(192,nclass)
        elif method in ('AMSoftmax','AAMSoftmax'):
            self.weight=nn.Parameter(torch.empty(nclass,192)); nn.init.xavier_uniform_(self.weight)
        elif method in ('GE2E','AngularProto','LogisticAL'):
            self.logscale=nn.Parameter(torch.tensor(float(np.log(cfg['scale']))))
            self.bias=nn.Parameter(torch.tensor(-5.))
    def logits(self,z,y):
        m=self.method; c=self.cfg
        if m in ('CE','AlternatingCE'):return c['scale']*self.head(z)
        u=F.linear(F.normalize(z,dim=1),F.normalize(self.weight,dim=1)).clamp(-1+1e-6,1-1e-6)
        mask=F.one_hot(y,u.shape[1]).bool(); margin=c['margin']
        if m=='AMSoftmax': t=u-margin
        else:
            # Standard ArcFace monotonic fallback for theta+m >= pi.
            t=u*np.cos(margin)-torch.sqrt((1-u*u).clamp_min(1e-12))*np.sin(margin)
            t=torch.where(u>np.cos(np.pi-margin),t,u-np.sin(np.pi-margin)*margin)
        return c['scale']*torch.where(mask,t,u)
    def forward(self,z,y):
        m=self.method; c=self.cfg
        if m in ('CE','AlternatingCE','AMSoftmax','AAMSoftmax'):
            logits=self.logits(z,y); return F.cross_entropy(logits,y),float((logits.argmax(1)==y).float().mean().detach())
        if m=='SupCon':return self.base.supcon_loss(z,y,c['temperature']),float('nan')
        z=F.normalize(z,dim=1); sim=z@z.T
        same=y[:,None]==y[None,:]; eye=torch.eye(len(y),device=y.device,dtype=torch.bool)
        pos=same & ~eye; neg=~same
        if m=='Triplet':
            dist=2-2*sim
            # Batch-hard: farthest positive and nearest negative, squared L2.
            dp=dist.masked_fill(~pos,-torch.inf).max(1).values
            dn=dist.masked_fill(~neg,torch.inf).min(1).values
            valid=pos.any(1)&neg.any(1)
            return F.relu(dp[valid]-dn[valid]+c['margin']).mean(),float('nan')
        w=self.logscale.clamp(-4,5).exp()
        if m=='LogisticAL':
            # All distinct unordered pairs, natural PK pair proportion, BCE mean.
            mask=torch.triu(torch.ones_like(same),diagonal=1)
            return F.binary_cross_entropy_with_logits((w*sim+self.bias)[mask],same[mask].float()),float('nan')
        # Grouping is explicit: PK sampler shuffles sample order.
        groups,ids=torch.unique(y,sorted=True,return_inverse=True)
        if m=='GE2E':
            oh=F.one_hot(ids,len(groups)).to(z.dtype)
            sums=oh.T@z; count=oh.sum(0)
            cent=F.normalize(sums/count[:,None],dim=1)
            leave=F.normalize((sums[ids]-z)/(count[ids,None]-1),dim=1)
            s=z@cent.T; target=(z*leave).sum(1)
            s=torch.where(oh.bool(),target[:,None],s)
            return F.cross_entropy(w*s+self.bias,ids),float('nan')
        if m=='AngularProto':
            # One query per speaker, remaining 3 as support. Randomized batch order.
            g=torch.stack([z[ids==k] for k in range(len(groups))])
            cent=F.normalize(g[:,:-1].mean(1),dim=1)
            return F.cross_entropy(w*(g[:,-1]@cent.T)+self.bias,torch.arange(len(g),device=y.device)),float('nan')
        raise ValueError(m)

class NeuralPLDA(nn.Module):
    """Trainable PCA affine -> length norm -> affine -> symmetric quadratic score.
    Initial score matches bao_sitw_audit.plda_score (up to FP error).
    Learnable threshold and soft DCF, with optional score anchoring on train pairs.
    """
    def __init__(self,p):
        super().__init__(); B,R=p['B'],p['R']; S=B+R; T=2*B+R
        invS=np.linalg.inv(S); invT=np.linalg.inv(T); invR=np.linalg.inv(R)
        P=.5*(invS-.5*(invT+invR)); Q=.5*(invR-invT)
        const=np.linalg.slogdet(S)[1]-.5*(np.linalg.slogdet(T)[1]+np.linalg.slogdet(R)[1])
        dim=len(B); self.f1=nn.Linear(len(p['center']),dim,dtype=torch.float64); self.f2=nn.Linear(dim,dim,dtype=torch.float64)
        with torch.no_grad():
            self.f1.weight.copy_(torch.tensor(p['proj'].T)); self.f1.bias.copy_(torch.tensor(-p['center']@p['proj']))
            self.f2.weight.copy_(torch.eye(dim)); self.f2.bias.copy_(torch.tensor(-p['mu']))
        self.P=nn.Parameter(torch.tensor(P,dtype=torch.float64)); self.Q=nn.Parameter(torch.tensor(Q,dtype=torch.float64))
        self.const=nn.Parameter(torch.tensor(const,dtype=torch.float64))
        self.theta=nn.Parameter(torch.tensor(0.,dtype=torch.float32))
        self.register_buffer('score_mu',torch.tensor(0.)); self.register_buffer('score_sd',torch.tensor(1.))
    def embed(self,x):return self.f2(F.normalize(self.f1(x),dim=1))
    def parts(self,z):
        P=(self.P+self.P.T)*.5; Q=(self.Q+self.Q.T)*.5
        return (z@P*z).sum(1),z@Q
    def matrix(self,x):
        z=self.embed(x); t,q=self.parts(z); return t[:,None]+t[None,:]+q@z.T+self.const
    @torch.no_grad()
    def scores(self,x,i,j):
        device=self.P.device; x=torch.as_tensor(x,dtype=self.P.dtype,device=device)
        z=self.embed(x); t,q=self.parts(z); vals=[]
        for k in range(0,len(i),65536):
            a=torch.as_tensor(i[k:k+65536],device=device); b=torch.as_tensor(j[k:k+65536],device=device)
            vals.append((t[a]+t[b]+(q[a]*z[b]).sum(1)+self.const).cpu().numpy())
        return np.concatenate(vals).astype(np.float64)

class LossExperiments:
    def __init__(self,nxt):
        self.n=nxt; self.a=nxt.a; self.b=nxt.b; self.device=nxt.device
        self.dest=nxt.out/'combinations_v5_losses'; self.dest.mkdir(parents=True,exist_ok=True)
        # Separate fresh runs with locked protocol; previous files read-only.
        spec=dict(version=1,seeds=SEEDS,final_seed=FINAL_SEED,epochs=EPOCHS,grid=GRID,lr=.001,weight_decay=.0001,identity=.05,pk=[8,4,100],nplda_pk=[16,4,100],selection='mean seed Dev EER, then mean MinDCF, then epoch, config index; zero epoch allowed; NPLDA also report DCF-selected',fusion='fixed equal weights, Dev score z-normalization; cosine direct average also reported')
        p=self.dest/'protocol.json'
        if p.exists():require(json.loads(p.read_text())==json.loads(json.dumps(spec)),'Protocol mismatch; use a fresh output directory')
        else:dump(p,spec)
        print('Loss experiments:',self.device,self.dest,flush=True)

    def _train(self,method,cfg,x,y,epochs,seed,callback=None):
        seed_all(seed); b=self.b; dev=self.device
        ds=b.EmbeddingDataset(b.l2(x),y)
        loader=DataLoader(ds,batch_sampler=b.PKBatchSampler(ds.y.numpy(),8,4,100,seed=seed),num_workers=0)
        m=b.fresh_model().to(dev); obj=Objective(method,cfg,len(ds.label_to_id),b).to(dev)
        opt=torch.optim.AdamW(list(m.parameters())+list(obj.parameters()),lr=.001,weight_decay=.0001)
        if method=='AlternatingCE':
            opt_m=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
            opt_h=torch.optim.AdamW(obj.parameters(),lr=.001,weight_decay=.0001)
        if callback:callback(0,m,{'loss':None,'objective':None,'identity':None,'train_acc':None})
        hist=[]
        for ep in range(1,epochs+1):
            m.train(); obj.train(); stats=[]
            for a,yb in loader:
                a=a.to(dev); yb=yb.to(dev)
                if method=='AlternatingCE':
                    # Two coordinate steps on same batch: frozen adapter, then frozen head.
                    # Same adapter update count as joint CE; extra head-only forward/backward.
                    m.eval()
                    with torch.no_grad(): z0=m(a)
                    loss_h,_=obj(z0,yb); opt_h.zero_grad(set_to_none=True); loss_h.backward()
                    torch.nn.utils.clip_grad_norm_(obj.parameters(),5.); opt_h.step()
                    m.train(); obj.requires_grad_(False); opt_now=opt_m
                else:opt_now=opt
                z=m(a); objloss,acc=obj(z,yb); identity=F.mse_loss(z,a); loss=objloss+.05*identity
                require(bool(torch.isfinite(loss)),f'Nonfinite {method} loss')
                opt_now.zero_grad(set_to_none=True); loss.backward()
                pars=list(m.parameters())+(list(obj.parameters()) if method!='AlternatingCE' else [])
                torch.nn.utils.clip_grad_norm_(pars,5.); opt_now.step()
                if method=='AlternatingCE':obj.requires_grad_(True)
                stats.append([loss.item(),objloss.item(),identity.item(),acc])
            s=np.asarray(stats); row=dict(epoch=ep,loss=float(s[:,0].mean()),objective=float(s[:,1].mean()),identity=float(s[:,2].mean()),train_acc=None if np.isnan(s[:,3]).all() else float(np.nanmean(s[:,3])))
            hist.append(row)
            if callback:callback(ep,m,{k:v for k,v in row.items() if k!='epoch'})
        return m,obj,hist

    def _train_nplda(self,cfg,x,y,epochs,seed,settings,callback=None):
        seed_all(seed); b=self.b; a=self.a; dev=self.device
        # Use same generative PLDA PCA dimensionality and shrinkage chosen previously on Dev.
        p=a.plda_fit(x,y,settings['dim'],settings['reg'],iters=30)
        m=NeuralPLDA(p).to(device=dev,dtype=torch.float64); ref=NeuralPLDA(p).to(device=dev,dtype=torch.float64).eval().requires_grad_(False)
        # Fit fixed training-only score scaling and initial threshold; no Eval/val data.
        i,j,yy=a.controlled_pairs(y); raw=a.plda_score(p,x,i,j); initial=m.scores(x,i,j)
        require(np.allclose(initial,raw,atol=3e-4,rtol=2e-4),'NPLDA initial score differs from generative PLDA')
        mu,sd=scale_fit(raw); z=scaled(raw,(mu,sd))
        order=np.argsort(-z,kind='stable'); scores=z[order]; lab=yy[order]
        ends=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(scores)-1]
        dcf=1-np.cumsum(lab)[ends]/lab.sum()+99*np.cumsum(1-lab)[ends]/(1-lab).sum()
        k=int(np.argmin(dcf)); threshold=float(scores[ends[k]]) if dcf[k]<1 else float(scores[0]+.1)
        with torch.no_grad():m.score_mu.fill_(mu); m.score_sd.fill_(sd); m.theta.fill_(threshold)
        ds=b.EmbeddingDataset(x,y); loader=DataLoader(ds,batch_sampler=b.PKBatchSampler(ds.y.numpy(),16,4,100,seed=seed),num_workers=0)
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
        if callback:callback(0,m,dict(loss=None,soft_dcf=None,anchor=None,threshold=threshold))
        hist=[]
        for ep in range(1,epochs+1):
            m.train(); stats=[]
            for x0,y0 in loader:
                x0=x0.to(device=dev,dtype=m.P.dtype); y0=y0.to(dev); sm=m.matrix(x0)
                mask=torch.triu(torch.ones_like(sm,dtype=torch.bool),diagonal=1); same=y0[:,None]==y0[None,:]
                s=(sm-m.score_mu)/m.score_sd
                prob=torch.sigmoid(cfg['slope']*(s-m.theta))
                soft=(1-prob[mask&same]).mean()+99*prob[mask&~same].mean()
                with torch.no_grad():r=ref.matrix(x0)
                anchor=(((sm-r)/m.score_sd)[mask]**2).mean(); loss=soft+cfg['anchor']*anchor
                require(bool(torch.isfinite(loss)),'Nonfinite NPLDA loss')
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.); opt.step()
                stats.append([loss.item(),soft.item(),anchor.item()])
            v=np.mean(stats,axis=0); row=dict(epoch=ep,loss=float(v[0]),soft_dcf=float(v[1]),anchor=float(v[2]),threshold=float(m.theta.detach()))
            hist.append(row)
            if callback:callback(ep,m,{k:v for k,v in row.items() if k!='epoch'})
        return m,None,hist

    def _scores(self,method,m,x,i,j):
        if method=='NPLDA':return m.scores(x,i,j)
        return self.a.cosine(self.b.transform(m,self.b.l2(x)),i,j)

    def _one(self,method,enc,slug,feat):
        a=self.a; d=self.n.dev(slug,feat); stem=f'{TAGS[method]}_{method}_{slug}_{feat}'
        end=self.dest/f'{stem}_done.json'; table=self.dest/f'{stem}_eval.csv'
        if end.exists() and all((self.dest/f'{stem}_{suffix}').is_file() for suffix in ('eval.csv','models.pt','scores.npz','dev_scores.npz','dev_trajectory.npz','dev_history.csv','dev_grid.csv','selected.json','final_history.json','reference_scales.json')):
            print('SKIP',stem,flush=True); return pd.read_csv(table)
        settings=d['sel']['PLDA']; nplda=method=='NPLDA'; train=self._train_nplda if nplda else self._train
        histories=[]; vals={}; # store scores for every seed/epoch to obtain mean metrics, NOT ensemble
        for k,cfg in enumerate(GRID[method]):
            for seed in SEEDS:
                def obs(ep,m,stat):
                    s=self._scores(method,m,d['xv'],d['vi'],d['vj'])
                    require(np.isfinite(s).all(),'Nonfinite Dev scores')
                    vals[k,seed,ep]=s
                    histories.append(dict(config=k,seed=seed,epoch=ep,**a.metrics(s,d['vy']),**stat))
                args=(method,cfg,d['xt'],d['yt'],EPOCHS,seed) if not nplda else (cfg,d['xt'],d['yt'],EPOCHS,seed,settings)
                train(*args,callback=obs)
                print(stem,'config',k,'seed',seed,'best Dev EER',round(min(r['eer_pct'] for r in histories if r['config']==k and r['seed']==seed),4),flush=True)
        np.savez_compressed(self.dest/f'{stem}_dev_trajectory.npz',labels=d['vy'],configs=np.arange(len(GRID[method])),seeds=np.array(SEEDS),epochs=np.arange(EPOCHS+1),scores=np.stack([np.stack([np.stack([vals[k,seed,ep] for ep in range(EPOCHS+1)]) for seed in SEEDS]) for k in range(len(GRID[method]))]))
        h=pd.DataFrame(histories); h.to_csv(self.dest/f'{stem}_dev_history.csv',index=False)
        agg=h.groupby(['config','epoch'],as_index=False)[['eer_pct','minDCF']].mean(); agg.to_csv(self.dest/f'{stem}_dev_grid.csv',index=False)
        # Zero step is eligible; different head inits do not affect identity embedding at epoch 0.
        criteria=['EER','DCF'] if nplda else ['EER']
        choices={}; final_models={}; final_scores={}; dev_scores={}; final_hist={}
        for criterion in criteria:
            key=['eer_pct','minDCF'] if criterion=='EER' else ['minDCF','eer_pct']
            r=agg.sort_values(key+['epoch','config']).iloc[0]; k,ep=int(r.config),int(r.epoch); cfg=GRID[method][k]
            name=method if criterion=='EER' else method+'_DCF_selected'
            choices[name]=dict(config=cfg,config_index=k,epoch=ep,mean_dev_eer=float(r.eer_pct),mean_dev_minDCF=float(r.minDCF),selection=criterion,final_seed=FINAL_SEED)
            # Use seed 1234 validation model scores for scaling; same seed used to refit.
            sv=vals[k,FINAL_SEED,ep]; dev_scores[name]=sv
            args=(method,cfg,d['xa'],d['ya'],ep,FINAL_SEED) if not nplda else (cfg,d['xa'],d['ya'],ep,FINAL_SEED,settings)
            model,head,hist=train(*args); final_hist[name]=hist
            final_models[name]=dict(model=state(model),head=None if head is None else state(head))
            # All choices made before accessing Eval data.
            final_scores[name]=model
        dump(self.dest/f'{stem}_selected.json',choices); dump(self.dest/f'{stem}_final_history.json',final_hist)
        e=self.n.evaluation(enc,slug,feat)
        scores={'baseline':e['old'][0],'LDA':e['ls'],'PLDA':e['ps'],'original_SupCon':e['old'][2]}
        lsc=scale_fit(d['ls']); psc=scale_fit(d['ps']); ls=scaled(e['ls'],lsc); ps=scaled(e['ps'],psc)
        ovs=self.n.original_dev_scores(slug,feat); osc=scale_fit(ovs); oz=scaled(e['old'][2],osc)
        scores.update({'LDA+PLDA_z50':.5*(ls+ps),'LDA+original_SupCon_direct':.5*(e['ls']+e['old'][2]),'LDA+original_SupCon_z50':.5*(ls+oz),'PLDA+original_SupCon_z50':.5*(ps+oz),'LDA+PLDA+original_SupCon_z_equal':(ls+ps+oz)/3})
        dump(self.dest/f'{stem}_reference_scales.json',dict(LDA=lsc,PLDA=psc,original_SupCon=osc))
        for name,model in final_scores.items():
            s=self._scores(method,model,e['xe'],e['i'],e['j']); require(np.isfinite(s).all(),'Nonfinite Eval scores')
            sc=scale_fit(dev_scores[name]); z=scaled(s,sc); choices[name]['score_scale']=sc
            scores[name]=s
            if not nplda:
                scores['LDA+'+name+'_direct']=.5*(e['ls']+s)
                scores['standardization+'+name+'_direct']=.5*(e['old'][1]+s)
                scores['PLDA+'+name+'_z50']=.5*(ps+z)
                scores['LDA+PLDA+'+name+'_z_equal']=(ls+ps+z)/3
            else:
                # NPLDA is a competing PLDA backend, not an embedding adapter.
                scores['LDA+'+name+'_z50']=.5*(ls+z)
                scores['LDA+'+name+'+original_SupCon_z_equal']=(ls+z+oz)/3
            if not nplda:scores['LDA+'+name+'_z50']=.5*(ls+z)
        df=pd.DataFrame([dict(method=k,**a.metrics(v,e['y'])) for k,v in scores.items()])
        df.to_csv(table,index=False); dump(self.dest/f'{stem}_selected.json',choices)
        torch.save(final_models,self.dest/f'{stem}_models.pt')
        np.savez_compressed(self.dest/f'{stem}_dev_scores.npz',labels=d['vy'],enroll_idx=d['vi'],test_idx=d['vj'],utt_ids=d['iv'],**dev_scores)
        # Save standalone scores; other fusion vectors can be reconstructed from saved scale and classical scores.
        np.savez_compressed(self.dest/f'{stem}_scores.npz',labels=e['y'],utt_ids=e['ids'],enroll_idx=e['i'],test_idx=e['j'],**{k:scores[k] for k in choices})
        dump(end,dict(completed=True,method=method,condition=[enc,feat])); print(df.round(5).to_string(index=False),flush=True)
        return df

    def run(self,method):
        require(method in GRID,'Unknown objective '+str(method)); rows=[]; errors=[]; tag=TAGS[method]
        with threadpool_limits(limits=2):
            for enc,feat,slug in self.n.conditions:
                try:rows.append(self._one(method,enc,slug,feat).assign(encoder=enc,feature=feat))
                except Exception as exc:
                    traceback.print_exc(); errors.append(dict(encoder=enc,feature=feat,error=repr(exc)))
        pd.DataFrame(errors,columns=['encoder','feature','error']).to_csv(self.dest/f'{tag}_{method}_errors.csv',index=False)
        if rows:pd.concat(rows,ignore_index=True).to_csv(self.dest/f'{tag}_{method}_all6_eval.csv',index=False)
        print(method,'Completed:',len(rows),'/6; errors:',errors,flush=True)
        if not rows:raise RuntimeError('All conditions failed; see error CSV')
        return pd.concat(rows,ignore_index=True)

    def report(self):
        rows=[]; statuses=[]
        for method,tag in TAGS.items():
            f=self.dest/f'{tag}_{method}_all6_eval.csv'
            if f.exists():
                d=pd.read_csv(f); rows.append(d.assign(objective=method)); n=d[['encoder','feature']].drop_duplicates().shape[0]
            else:n=0
            statuses.append(dict(objective=method,completed=n,expected=6))
        pd.DataFrame(statuses).to_csv(self.dest/'completion.csv',index=False)
        if rows:
            df=pd.concat(rows,ignore_index=True); df.to_csv(self.dest/'losses_all_eval.csv',index=False)
            # Only full six-condition means, no silently partial averages.
            su=df.groupby(['objective','method'],as_index=False).agg(n=('eer_pct','size'),eer_pct=('eer_pct','mean'),minDCF=('minDCF','mean'))
            su[su.n==6].to_csv(self.dest/'losses_macro_all6.csv',index=False)
            full=su[su.n==6]
            # Compact table: one row per objective; no means over incomplete conditions.
            compact=[]
            names=list(GRID)+['original_SupCon']
            for name in names:
                group=full[full.objective==name] if name!='original_SupCon' else full[full.objective==full.objective.iloc[0]] if len(full) else full
                methods={'alone':name,'LDA_direct':'LDA+'+name+'_direct','LDA_z50':'LDA+'+name+'_z50','PLDA_z50':'PLDA+'+name+'_z50','triple':'LDA+PLDA+'+name+'_z_equal'}
                if name=='NPLDA':methods['triple']='LDA+NPLDA+original_SupCon_z_equal'
                row={'objective':name}
                for col,method in methods.items():
                    r=group[group.method==method]
                    if len(r)==1:
                        row[col+'_eer_pct']=float(r.eer_pct.iloc[0]); row[col+'_minDCF']=float(r.minDCF.iloc[0])
                if 'alone_eer_pct' in row:compact.append(row)
            if compact:
                cc=pd.DataFrame(compact); cc.to_csv(self.dest/'loss_comparison_compact.csv',index=False); print(cc.round(4).to_string(index=False))
            else:print('No complete six-condition objective yet.')
        out=Path('/content/SITW_LOSS_COMPARISON_RESULTS_20261129.zip')
        if not out.parent.exists():out=self.dest/out.name
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dest.iterdir()):
                if p.suffix in ('.csv','.json'):z.write(p,p.name)
        return out
