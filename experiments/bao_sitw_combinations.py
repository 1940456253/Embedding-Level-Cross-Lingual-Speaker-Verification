"""SITW combination experiments: reuse exact caches and official trial order.
Run via the additional notebook cells. Original results are read-only.
"""
from pathlib import Path
import json, random, hashlib, zipfile
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from threadpoolctl import threadpool_limits

CONDITIONS = [('ECAPA-TDNN','mfcc','ecapa'),('ECAPA-TDNN','fbank','ecapa'),
              ('Res2Net','mfcc','res2net'),('Res2Net','fbank','res2net'),
              ('X-Vector','mfcc','xvector'),('X-Vector','fbank','xvector')]
SEEDS = (1234,2027,3407)
GRID = [(d,r) for d in (16,32,48) for r in (.01,.05,.1)]

# Original ECAPA adapter, sampler, and loss (same parameterization and training).
class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.x = torch.as_tensor(embeddings, dtype=torch.float32)
        unique = sorted(set(map(str, labels)))
        self.label_to_id = {speaker: i for i, speaker in enumerate(unique)}
        self.y = torch.tensor([self.label_to_id[str(s)] for s in labels], dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class PKBatchSampler(Sampler):
    def __init__(self, labels, p, k, batches_per_epoch, seed=0):
        self.labels = np.asarray(labels)
        self.p = int(p)
        self.k = int(k)
        self.batches = int(batches_per_epoch)
        self.seed = int(seed)
        self.iteration = 0
        self.by_label = {
            label: np.where(self.labels == label)[0]
            for label in sorted(set(self.labels.tolist()))
        }
        if len(self.by_label) < self.p:
            raise ValueError(f'Need P={self.p} speakers, found {len(self.by_label)}')

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.iteration)
        self.iteration += 1
        labels = np.asarray(list(self.by_label.keys()), dtype=object)
        for _ in range(self.batches):
            selected_labels = rng.choice(labels, self.p, replace=False)
            batch = []
            for label in selected_labels:
                indices = self.by_label[label]
                chosen = rng.choice(indices, self.k, replace=(len(indices) < self.k))
                batch.extend(chosen.tolist())
            rng.shuffle(batch)
            yield batch


class WideResidualAdapter(nn.Module):
    def __init__(self, dim=192, hidden_dim=384, dropout=0.40, alpha_init=0.1):
        super().__init__()
        self.fc1 = nn.Linear(int(dim), int(hidden_dim))
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(dim))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def residual(self, x):
        return self.fc2(self.dropout(self.activation(self.fc1(x))))

    def forward(self, x):
        return x + self.alpha * self.residual(x)


def supcon_loss(z, labels, temperature=0.07):
    z = F.normalize(z, dim=1)
    logits = z @ z.T / float(temperature)
    labels = labels.view(-1, 1)
    same = labels.eq(labels.T)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = same & ~eye
    valid = positive.any(dim=1)
    if not valid.any():
        return z.sum() * 0.0
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits) * (~eye).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_positive = (
        (positive.float() * log_prob).sum(dim=1)
        / positive.float().sum(dim=1).clamp_min(1)
    )
    return -mean_positive[valid].mean()



def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')

def model_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def fresh_model(state=None):
    m=WideResidualAdapter()
    if state is not None: m.load_state_dict(state,strict=True)
    return m

def load_pt(path):
    # Trusted local checkpoints from the user's own training.
    try: return torch.load(path,map_location='cpu',weights_only=True)
    except TypeError: return torch.load(path,map_location='cpu')

def l2(x):
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

@torch.no_grad()
def transform(model, x):
    model.eval(); device=next(model.parameters()).device
    return torch.cat([F.normalize(model(torch.as_tensor(a,dtype=torch.float32,device=device)),dim=1).cpu()
                      for a in np.array_split(x,max(1,(len(x)+2047)//2048))]).numpy().astype(np.float64)

def train(x,y,epochs,seed,device,callback=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    ds=EmbeddingDataset(l2(x),y)
    loader=DataLoader(ds,batch_sampler=PKBatchSampler(ds.y.numpy(),8,4,100,seed=seed),num_workers=0)
    m=fresh_model().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    hist=[]
    if callback: callback(0,m,dict(loss=None,supcon=None,identity=None))
    for ep in range(1,epochs+1):
        m.train(); sums=np.zeros(3)
        for a,b in loader:
            a=a.to(device); b=b.to(device); z=m(a)
            s=supcon_loss(z,b,.07); q=F.mse_loss(z,a); loss=s+.05*q
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step()
            sums += [loss.item(),s.item(),q.item()]
        stats=dict(zip(('loss','supcon','identity'),(sums/len(loader)).tolist()))
        hist.append(dict(epoch=ep,**stats))
        if callback: callback(ep,m,stats)
    return m,hist

class Experiments:
    def __init__(self,root,out,audit,device=None):
        self.root=Path(root); self.out=Path(out); self.audit=audit
        self.dest=self.out/'combinations_v1'; self.dest.mkdir(parents=True,exist_ok=True)
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.set_num_threads(2)
        # Match the original CUDA precision policy when a GPU is used.
        if self.device.type=='cuda':
            torch.backends.cuda.matmul.allow_tf32=True
            torch.backends.cudnn.allow_tf32=True
            torch.set_float32_matmul_precision('high')
        else:
            torch.set_float32_matmul_precision('highest')
        self.cache=self.root/audit.ECAPA/'cache'/audit.MODE
        self.valroot=self.root/'exp'/'speaker50_wide384_finetune_afsc_duration'
        self.selected=json.loads((self.out/'backend_selected.json').read_text())
        require((self.out/'all6_backend_eval.csv').is_file(),'Run the previous all-6 backend experiment first.')
        self.baseline=pd.read_csv(self.out/'all6_backend_eval.csv')
        require(len(self.baseline)==36,'Previous all-6 table is incomplete.')
        self._dev=None; self._eval=None; self._original=None
        print('Device:',self.device,'; results:',self.dest)

    def metrics(self,s,y): return self.audit.metrics(s,y)
    def write_result(self,name,scores,labels,i=None,j=None,extra=None):
        rows=[dict(method=k,**self.metrics(v,labels)) for k,v in scores.items()]
        df=pd.DataFrame(rows)
        np.savez_compressed(self.dest/f'{name}_scores.npz',labels=labels,**scores,
                            **({} if i is None else dict(enroll_idx=i,test_idx=j)),**(extra or {}))
        df.to_csv(self.dest/f'{name}_eval.csv',index=False)
        print(df.to_string(index=False),flush=True); return df

    def read_backend(self,slug,feat):
        with np.load(self.out/f'{slug}_{feat}_backend_scores.npz',allow_pickle=False) as a:
            d={k:a[k] for k in a.files}
        self.audit.official_counts(d['labels']); return d

    def fusion(self):
        """A: 50:50 cosine-score average, no training or Eval weight selection."""
        ref=self.read_backend('ecapa','fbank'); rows=[]
        re=ref['utt_ids'][ref['enroll_idx']]; rt=ref['utt_ids'][ref['test_idx']]
        for enc,feat,slug in CONDITIONS:
            d=self.read_backend(slug,feat); y,old,_=self.audit.read_scores(self.root,enc,feat)
            require(np.array_equal(y,d['labels']) and np.array_equal(y,ref['labels']),'Label order mismatch')
            require(np.array_equal(d['utt_ids'][d['enroll_idx']],re) and np.array_equal(d['utt_ids'][d['test_idx']],rt),'Trial ID order mismatch')
            scores={'adapter':old[2],'fusion_original':old[3],'LDA':d['lda_scores'],
                    'PLDA':d['plda_scores'],'LDA_Adapter_50_50':.5*d['lda_scores']+.5*old[2]}
            r=self.write_result(f'A_{slug}_{feat}',scores,y,d['enroll_idx'],d['test_idx'],dict(utt_ids=d['utt_ids']))
            rows.append(r.assign(encoder=enc,feature=feat))
        df=pd.concat(rows,ignore_index=True); df.to_csv(self.dest/'A_all6_eval.csv',index=False)
        return df[['encoder','feature','method','eer_pct','minDCF']]

    def dev(self):
        if self._dev is not None: return self._dev
        a=self.audit; c=self.valroot/'cache'
        xt,yt,it=a.load_dev_cache(c/'fbank_train_embeddings.npz')
        xv,yv,iv=a.load_dev_cache(c/'fbank_eval_embeddings.npz')
        xa,ya,ia=a.load_dev_cache(self.cache/'pretrained_fbank_all_dev_embeddings.npz')
        require((len(xt),len(xv),len(xa))==(992,354,1958),'Dev count mismatch')
        require((len(set(yt)),len(set(yv)),len(set(ya)))==(60,59,119) and not set(yt)&set(yv),'Dev split mismatch')
        lookup=dict(zip(ia,ya)); require(all(lookup.get(u)==s for u,s in zip(np.r_[it,iv],np.r_[yt,yv])),'Dev IDs mismatch')
        vi,vj,vy=a.controlled_pairs(yv)
        require((int(vy.sum()),len(vy)-int(vy.sum()))==(885,6871),'Dev trial count mismatch')
        reg=self.selected['LDA']['reg']; mu,w=a.fit_lda(xt,yt,reg)
        with np.load(self.out/'ecapa_fbank_backend_models.npz') as f: ma,wa=f['lda_mu'],f['lda_w']
        ma2,wa2=a.fit_lda(xa,ya,reg)
        require(np.allclose(ma,ma2,atol=1e-10) and np.allclose(wa,wa2,rtol=1e-7,atol=1e-8),'Final LDA mismatch')
        require(abs(self.metrics(a.cosine((xv-mu)@w,vi,vj),vy)['eer_pct']-self.selected['LDA']['dev_eer_pct'])<.02,'Dev LDA mismatch')
        self._dev=dict(xt=xt,yt=yt,it=it,xv=xv,yv=yv,iv=iv,xa=xa,ya=ya,ia=ia,vi=vi,vj=vj,vy=vy,
                       mu=mu,w=w,ma=ma,wa=wa,zt=l2((xt-mu)@w),zv=l2((xv-mu)@w),za=l2((xa-ma)@wa))
        return self._dev

    def evaluation(self):
        if self._eval is not None: return self._eval
        d=self.dev(); a=self.audit; b=self.read_backend('ecapa','fbank')
        with np.load(self.cache/f'pretrained_fbank_sitw_eval_{a.MODE}.npz',allow_pickle=False) as f:
            xe=f['embs'].astype(np.float64); ids=f['utt_ids'].astype(str)
        require(xe.shape==(2883,192) and len(set(ids))==2883,'Eval embedding shape mismatch')
        require(set(ids)==set(b['utt_ids']),'Eval IDs mismatch'); ix={u:k for k,u in enumerate(ids)}
        i=np.array([ix[u] for u in b['utt_ids'][b['enroll_idx']]])
        j=np.array([ix[u] for u in b['utt_ids'][b['test_idx']]])
        y,old,_=a.read_scores(self.root,'ECAPA-TDNN','fbank')
        require(np.array_equal(y,b['labels']),'Official label mismatch')
        require(np.allclose(a.cosine(xe,i,j),old[0],atol=2e-6,rtol=0),'Baseline scores mismatch')
        ze=l2((xe-d['ma'])@d['wa'])
        require(np.allclose(a.cosine(ze,i,j),b['lda_scores'],atol=2e-6,rtol=0),'LDA scores mismatch')
        self._eval=dict(xe=xe,ze=ze,ids=ids,i=i,j=j,y=y,old=old,lda=b['lda_scores'],plda=b['plda_scores'])
        return self._eval

    def _select_plda(self,name,xt,xv,d):
        rows=[]
        for dim,reg in GRID:
            p=self.audit.plda_fit(xt,d['yt'],dim,reg,iters=30)
            scores=self.audit.plda_score(p,xv,d['vi'],d['vj'])
            rows.append(dict(dim=dim,reg=reg,**self.metrics(scores,d['vy'])))
        df=pd.DataFrame(rows); df.to_csv(self.dest/f'{name}_dev_selection.csv',index=False)
        r=df.sort_values(['eer_pct','minDCF','dim','reg']).iloc[0]
        best=dict(dim=int(r.dim),reg=float(r.reg),dev_eer_pct=float(r.eer_pct),dev_minDCF=float(r.minDCF))
        write_json(self.dest/f'{name}_selected.json',best); print(name,'selected on Dev:',best,flush=True)
        return best

    def _finish_plda(self,name,best,xa,xe,d,extra_scores):
        p=self.audit.plda_fit(xa,d['ya'],best['dim'],best['reg'],iters=30)
        e=self.evaluation(); s=self.audit.plda_score(p,xe,e['i'],e['j'])
        np.savez_compressed(self.dest/f'{name}_model.npz',**p)
        return self.write_result(name,{'LDA':e['lda'],'PLDA':e['plda'],**extra_scores,name:s},e['y'],e['i'],e['j'],dict(utt_ids=e['ids']))

    def lda_adapter(self):
        """B: fixed whitening -> identical SupCon adapter; choose epoch by 3-seed mean scores on Dev."""
        d=self.dev(); a=self.audit; rows=[]; scores={}; seed_states={}
        for seed in SEEDS:
            def observe(ep,m,stats):
                v=transform(m,d['zv']); s=a.cosine(v,d['vi'],d['vj'])
                scores.setdefault(ep,[]).append(s)
                rows.append(dict(seed=seed,epoch=ep,**stats,**self.metrics(s,d['vy'])))
                if seed==1234: seed_states[ep]=model_state(m)
                print('B Dev seed',seed,'epoch',ep,'EER',round(rows[-1]['eer_pct'],4),flush=True)
            train(d['zt'],d['yt'],10,seed,self.device,observe)
        pd.DataFrame(rows).to_csv(self.dest/'B_dev_per_seed.csv',index=False)
        table=pd.DataFrame([dict(epoch=ep,**self.metrics(np.mean(s,axis=0),d['vy'])) for ep,s in scores.items()])
        table.to_csv(self.dest/'B_dev_selection.csv',index=False)
        # 0 is the reference, not a candidate for a trained adapter.
        r=table[table.epoch>0].sort_values(['eer_pct','minDCF','epoch']).iloc[0]; epoch=int(r.epoch)
        best=dict(epoch=epoch,dev_eer_pct=float(r.eer_pct),dev_minDCF=float(r.minDCF),dev_epoch0_eer_pct=float(table.loc[table.epoch==0,'eer_pct'].iloc[0]),selection_seeds=list(SEEDS),final_seed=1234)
        write_json(self.dest/'B_selected.json',best); print('B selected:',best,flush=True)
        torch.save(dict(state_dict=seed_states[epoch],epoch=epoch),self.dest/'B_dev_adapter.pt')
        final,h=train(d['za'],d['ya'],epoch,1234,self.device)
        torch.save(dict(state_dict=model_state(final),epoch=epoch),self.dest/'B_final_adapter.pt')
        pd.DataFrame(h).to_csv(self.dest/'B_final_training.csv',index=False)
        e=self.evaluation(); s=a.cosine(transform(final,e['ze']),e['i'],e['j'])
        return self.write_result('B_LDA_Adapter',{'LDA':e['lda'],'PLDA':e['plda'],'adapter_original':e['old'][2],'LDA_Adapter':s},e['y'],e['i'],e['j'],dict(utt_ids=e['ids']))

    def _original_models(self):
        if self._original is not None: return self._original
        d=self.dev(); seed=1234; epoch=9
        valpath=self.valroot/'fbank_wide384_drop040'/'wide_h384_drop040'/f'seed_{seed}'/f'adapter_epoch_{epoch:02d}.pt'
        if valpath.is_file():
            raw=load_pt(valpath); require(int(raw['epoch'])==epoch and int(raw['seed'])==seed,'Dev adapter checkpoint mismatch')
            v=fresh_model(raw['state_dict']).to(self.device); print('Loaded original Dev adapter:',valpath)
        else:
            print('Original Dev checkpoint absent; re-training same Dev split/settings:',valpath,flush=True)
            v,h=train(d['xt'],d['yt'],epoch,seed,self.device)
            pd.DataFrame(h).to_csv(self.dest/'C_original_dev_retrained_history.csv',index=False)
            torch.save(dict(state_dict=model_state(v),epoch=epoch,seed=seed),self.dest/'C_original_dev_retrained.pt')
        finalpath=self.root/self.audit.ECAPA/'models'/'fbank'/f'seed_{seed}'/'final_bundle.pt'
        require(finalpath.is_file(),f'Original final adapter checkpoint required: {finalpath}')
        raw=load_pt(finalpath)
        require(int(raw['epochs'])==epoch and int(raw['seed'])==seed and int(raw['adapter_hidden_dim'])==384 and abs(float(raw['adapter_dropout'])-.4)<1e-6,'Final original adapter settings mismatch')
        f=fresh_model(raw['adapter_state_dict']).to(self.device)
        self._original=v,f; return self._original

    def adapter_plda(self):
        """C: original adapter -> PLDA. New backend grid on transformed Dev only."""
        d=self.dev(); v,f=self._original_models()
        at=transform(v,l2(d['xt'])); av=transform(v,l2(d['xv']))
        best=self._select_plda('C_Adapter_PLDA',at,av,d)
        aa=transform(f,l2(d['xa'])); e=self.evaluation(); ae=transform(f,l2(e['xe']))
        recomputed=self.audit.cosine(ae,e['i'],e['j'])
        difference=float(np.max(np.abs(recomputed-e['old'][2])))
        m=self.metrics(recomputed,e['y']); oldm=self.metrics(e['old'][2],e['y'])
        write_json(self.dest/'C_original_adapter_reproduction.json',dict(max_abs_score_difference=difference,recomputed=m,saved=oldm,device=str(self.device)))
        require(difference<=.002 and abs(m['eer_pct']-oldm['eer_pct'])<=.05 and abs(m['minDCF']-oldm['minDCF'])<=.003,'Original adapter scores do not reproduce; stop before PLDA evaluation')
        print('Original adapter reproduction:',difference,m,flush=True)
        return self._finish_plda('C_Adapter_PLDA',best,aa,ae,d,{'adapter_original':e['old'][2]})

    def lda_plda(self):
        """D: statistical-only control. Same normalized LDA features as B."""
        d=self.dev(); best=self._select_plda('D_LDA_PLDA',d['zt'],d['zv'],d)
        e=self.evaluation(); return self._finish_plda('D_LDA_PLDA',best,d['za'],e['ze'],d,{})

    def triple(self):
        """E: B's exact trained adapters -> PLDA, no re-training of B."""
        d=self.dev(); path=self.dest/'B_selected.json'
        require(path.is_file(),'Run experiment B before E.')
        epoch=json.loads(path.read_text())['epoch']
        v=load_pt(self.dest/'B_dev_adapter.pt'); f=load_pt(self.dest/'B_final_adapter.pt')
        require(v['epoch']==f['epoch']==epoch,'B checkpoint epoch mismatch')
        v=fresh_model(v['state_dict']).to(self.device); f=fresh_model(f['state_dict']).to(self.device)
        at=transform(v,d['zt']); av=transform(v,d['zv']); best=self._select_plda('E_LDA_Adapter_PLDA',at,av,d)
        aa=transform(f,d['za']); e=self.evaluation(); ae=transform(f,e['ze']); s=self.audit.cosine(ae,e['i'],e['j'])
        with np.load(self.dest/'B_LDA_Adapter_scores.npz') as b:
            require(np.array_equal(e['y'],b['labels']) and np.allclose(s,b['LDA_Adapter'],atol=2e-3,rtol=0) and abs(self.metrics(s,e['y'])['eer_pct']-self.metrics(b['LDA_Adapter'],e['y'])['eer_pct'])<=.05,'B scores mismatch')
        return self._finish_plda('E_LDA_Adapter_PLDA',best,aa,ae,d,{'LDA_Adapter':s})

    def few_speakers(self):
        """F: fixed-setting pilot. Nested subsets of 60 Dev training speakers; same 3 subsets for all methods.
        Hyperparameters were already chosen with the larger Dev split. Not a strict total-data-budget study.
        """
        d=self.dev(); a=self.audit
        ep=int(json.loads((self.dest/'B_selected.json').read_text())['epoch'])
        e=self.evaluation(); rows=[]; subsets=[]
        for seed in SEEDS:
            order=np.random.default_rng(seed).permutation(np.unique(d['yt']))
            for n in (10,20,40):
                ss=order[:n]; keep=np.isin(d['yt'],ss); x=d['xt'][keep]; y=d['yt'][keep]
                require(len(np.unique(y))==n,'Subset mismatch')
                subsets.append(dict(subset_seed=seed,speakers=n,utterances=len(x),speaker_ids=ss.tolist()))
                mu,w=a.fit_lda(x,y,self.selected['LDA']['reg']); z=l2((x-mu)@w); ze=l2((e['xe']-mu)@w)
                reg=self.selected['PLDA']['reg']; dim=min(self.selected['PLDA']['dim'],n-1)
                p=a.plda_fit(x,y,dim,reg,iters=30)
                m,h=train(x,y,9,1234,self.device); m2,h2=train(z,y,ep,1234,self.device)
                scores={'baseline':e['old'][0],'LDA':a.cosine(ze,e['i'],e['j']),
                        'PLDA':a.plda_score(p,e['xe'],e['i'],e['j']),
                        'Adapter':a.cosine(transform(m,l2(e['xe'])),e['i'],e['j']),
                        'LDA_Adapter':a.cosine(transform(m2,ze),e['i'],e['j'])}
                rows += [dict(subset_seed=seed,speakers=n,utterances=len(x),method=k,**self.metrics(v,e['y'])) for k,v in scores.items()]
                pd.DataFrame(rows).to_csv(self.dest/'F_few_speakers_runs.csv',index=False)
                write_json(self.dest/'F_subsets.json',subsets)
                print('F',seed,n,pd.DataFrame(rows[-5:]).to_string(index=False),flush=True)
        df=pd.DataFrame(rows); r=df.groupby(['speakers','method'])[['eer_pct','minDCF']].agg(['mean','std']).reset_index()
        r.columns=['speakers','method','eer_mean','eer_std','minDCF_mean','minDCF_std']; r.to_csv(self.dest/'F_few_speakers_summary.csv',index=False); return r

    def report(self):
        path=Path('/content/SITW_COMBINATION_RESULTS_20261129.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.dest.rglob('*')):
                if f.is_file(): z.write(f,f.relative_to(self.dest))
        print('Saved:',path); return path
