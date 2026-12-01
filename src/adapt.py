"""Local embedding-level CN-Celeb2 -> SITW adaptation and official Eval scoring.

Core statistical/metric-learning methods follow the supplied paper code.
The paper's seven full ablation suites and old cache-dependent validation
checks are NOT automatically reproduced by this independent entry point.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_curve

from teacher_methods import (fit_lda, plda_fit, plda_score, controlled_pairs,
                             cosine, norm, WideResidualAdapter, PKBatchSampler,
                             EmbeddingDataset, supcon_loss, batch_hard_triplet)
from torch.utils.data import DataLoader

CONDITIONS = [(e, f) for e in ('ecapa','res2net','xvector') for f in ('mfcc','fbank')]


def load_split(path, need_labels):
    with np.load(path, allow_pickle=False) as a:
        x = np.asarray(a['embeddings'], np.float64)
        ids = a['utt_ids'].astype(str)
        y = a['spks'].astype(str) if need_labels else None
    if x.ndim != 2 or x.shape[1] != 192 or len(ids) != len(x):
        raise ValueError(f'Expected [N,192] embedding matrix with IDs: {path}')
    if not np.isfinite(x).all() or len(set(ids)) != len(ids):
        raise ValueError(f'Nonfinite embeddings or duplicate IDs: {path}')
    if need_labels and len(y) != len(ids):
        raise ValueError(f'Missing Dev speaker labels: {path}')
    return x, ids, y


def dev_split(y):
    speakers = np.array(sorted(set(y)))
    rng = np.random.default_rng(42); rng.shuffle(speakers)
    n = max(1, min(len(speakers)-1, round(.5*len(speakers))))
    train = np.isin(y, speakers[:n])
    validation = []
    for speaker in speakers[n:]:
        validation.extend(np.where(y == speaker)[0][:6].tolist())
    vi = np.asarray(validation, int)
    if train.sum() < 2 or len(vi) < 2:
        raise ValueError('Insufficient speaker-disjoint Dev selection data')
    return np.where(train)[0], vi


def read_trials(enroll_file, trials_file, eval_ids):
    lookup = {u:i for i,u in enumerate(eval_ids)}
    enroll = {}
    with open(enroll_file, encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip() or line.startswith('#'): continue
            model, path = line.split()[:2]
            utterance = Path(path).stem
            if model in enroll and enroll[model] != utterance:
                raise ValueError(f'Ambiguous enrollment model: {model}')
            enroll[model] = utterance
    ii=[]; jj=[]; labels=[]
    with open(trials_file, encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip() or line.startswith('#'): continue
            model, path, key = line.split()[:3]
            if key not in ('tgt','target','imp','nontgt','nontarget'):
                raise ValueError(f'Unknown SITW trial label: {key}')
            ii.append(lookup[enroll[model]])
            jj.append(lookup[Path(path).stem])
            labels.append(int(key in ('tgt','target')))
    y = np.asarray(labels, int)
    if not len(y) or len(np.unique(y)) != 2:
        raise ValueError('The official Eval trials must include target and non-target pairs')
    return np.asarray(ii),np.asarray(jj),y


def metrics(scores, labels):
    fpr,tpr,_ = roc_curve(labels, scores, pos_label=1)
    fnr=1-tpr; k=np.argmin(abs(fpr-fnr))
    return dict(eer_pct=50*(float(fpr[k])+float(fnr[k])),
                minDCF=float(np.min(fnr+99*fpr)))


def train_adapter(x, y, epochs, objective, margin, seed, device, callback=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    ds=EmbeddingDataset(norm(x), y)
    loader=DataLoader(ds,batch_sampler=PKBatchSampler(ds.y.numpy(),8,4,100,seed=seed),num_workers=0)
    model=WideResidualAdapter().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    for epoch in range(1,epochs+1):
        model.train()
        for z, labels in loader:
            z=z.to(device);labels=labels.to(device)
            adapted=model(z)
            loss=(supcon_loss(adapted,labels,.07) if objective=='supcon'
                  else batch_hard_triplet(adapted,labels,margin))
            loss=loss+.05*F.mse_loss(adapted,z)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);optimizer.step()
        if callback is not None:
            callback(epoch,model)
    return model


@torch.no_grad()
def adapter_embeddings(model, x, device):
    model.eval(); out=[]
    for begin in range(0,len(x),512):
        t=torch.as_tensor(norm(x[begin:begin+512]),dtype=torch.float32,device=device)
        out.append(F.normalize(model(t),dim=1).cpu().numpy())
    return np.concatenate(out)


def run_condition(args,encoder,feature):
    dev_path=args.embedding_root/f'{encoder}_{feature}_dev.npz'
    eval_path=args.embedding_root/f'{encoder}_{feature}_eval.npz'
    xd,dev_ids,yd=load_split(dev_path, True)
    xe,eval_ids,_=load_split(eval_path, False)
    ti,vi=dev_split(yd)
    v_i,v_j,v_y=controlled_pairs(yd[vi])
    ei,ej,ey=read_trials(args.enroll_list,args.trial_key,eval_ids)
    baseline=cosine(xe,ei,ej)
    rows=[dict(encoder=encoder,feature=feature,method='Unadapted',**metrics(baseline,ey))]
    scores={'Unadapted':baseline}
    selected={}
    best=None
    for reg in (.001,.01,.05,.1,.25,.5):
        mu,w=fit_lda(xd[ti],yd[ti],reg)
        value=metrics(cosine((xd[vi]-mu)@w,v_i,v_j),v_y)
        candidate=(value['eer_pct'],value['minDCF'],reg)
        if best is None or candidate<best: best=candidate
    lda_reg=best[2]
    mu,w=fit_lda(xd,yd,lda_reg)
    scores['LDA']=cosine((xe-mu)@w,ei,ej)
    selected['LDA']={'regularization':lda_reg}
    best=None
    for dim in (16,32,48):
        for reg in (.01,.05,.1):
            p=plda_fit(xd[ti],yd[ti],dim,reg,iters=30)
            value=metrics(plda_score(p,xd[vi],v_i,v_j),v_y)
            candidate=(value['eer_pct'],value['minDCF'],dim,reg)
            if best is None or candidate<best: best=candidate
    dim,reg=best[2:]
    p=plda_fit(xd,yd,dim,reg,iters=30)
    scores['PLDA']=plda_score(p,xe,ei,ej)
    selected['PLDA']={'dimension':dim,'regularization':reg}
    device=torch.device(args.device)
    for method in ('supcon','triplet'):
        best=None
        for margin in ((0.,) if method=='supcon' else (.1,.3,.5)):
            def validate(epochs,model):
                nonlocal best
                value=metrics(cosine(adapter_embeddings(model,xd[vi],device),v_i,v_j),v_y)
                candidate=(value['eer_pct'],value['minDCF'],epochs,margin)
                if best is None or candidate<best: best=candidate
            train_adapter(xd[ti],yd[ti],args.max_epochs,method,margin,args.seed,device,
                          callback=validate)
        epochs,margin=best[2:]
        model=train_adapter(xd,yd,epochs,method,margin,args.seed,device)
        scores[method.upper()]=cosine(adapter_embeddings(model,xe,device),ei,ej)
        selected[method]={'epochs':epochs,'margin':margin}
        torch.save(model.state_dict(),args.output/f'{encoder}_{feature}_{method}.pt')
    # Fixed equal-weight averaging; never choose fusion weight using Eval labels.
    scores['LDA+SupCon']=.5*scores['LDA']+.5*scores['SUPCON']
    scores['LDA+Triplet']=.5*scores['LDA']+.5*scores['TRIPLET']
    for name,value in scores.items():
        if name!='Unadapted':
            rows.append(dict(encoder=encoder,feature=feature,method=name,**metrics(value,ey)))
    pd.DataFrame(rows).to_csv(args.output/f'{encoder}_{feature}_metrics.csv',index=False)
    np.savez_compressed(args.output/f'{encoder}_{feature}_scores.npz',labels=ey,**scores)
    (args.output/f'{encoder}_{feature}_selected.json').write_text(json.dumps(selected,indent=2))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embedding-root',type=Path,required=True)
    p.add_argument('--enroll-list',type=Path,required=True,help='Official SITW Eval enroll-core.lst')
    p.add_argument('--trial-key',type=Path,required=True,help='Official SITW Eval core-core.lst')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-epochs',type=int,default=10)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--encoder',choices=['all','ecapa','res2net','xvector'],default='all')
    p.add_argument('--feature',choices=['all','mfcc','fbank'],default='all')
    args=p.parse_args()
    if args.max_epochs < 1: raise ValueError('--max-epochs must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for enc,feat in CONDITIONS:
        if args.encoder not in ('all',enc) or args.feature not in ('all',feat):continue
        print('Processing',enc,feat,flush=True)
        rows+=run_condition(args,enc,feat)
    pd.DataFrame(rows).to_csv(args.output/'all6_metrics.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
