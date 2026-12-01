"""Core numerical routines adapted from Takenawa's supplied experiment code.

Statistical backend equations, the residual adapter, PK sampling, supervised
contrastive loss, and batch-hard triplet objective retain the supplied logic.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler
from scipy.linalg import eigh


def norm(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def cosine(z,i,j):
    z=norm(z)
    return np.sum(z[i]*z[j],axis=1)


def within(x,y):
    residuals=np.vstack([x[y==speaker]-x[y==speaker].mean(axis=0)
                         for speaker in np.unique(y)])
    return residuals.T@residuals/len(x)


def shrink(s,reg):
    scale=max(np.trace(s)/len(s),1e-12)
    return (1-reg)*(s+s.T)/2+reg*scale*np.eye(len(s))


def fit_lda(x,y,reg):
    mu=x.mean(axis=0)
    values,vectors=eigh(shrink(within(x,y),reg))
    floor=max(values[-1]*1e-8,1e-12)
    w=(vectors*(1/np.sqrt(np.maximum(values,floor))))@vectors.T
    return mu,w


def plda_fit(x,y,dim,reg,iters=30):
    center=x.mean(axis=0); z=x-center
    _,vectors=eigh(z.T@z/len(z));proj=vectors[:,-dim:]
    z=norm(z@proj);mu=z.mean(axis=0);z=z-mu
    groups=[z[y==speaker] for speaker in np.unique(y)]
    n=np.array([len(group) for group in groups]);sums=np.stack([g.sum(axis=0) for g in groups])
    total=z.T@z;R=shrink(within(z,y),reg)
    means=sums/n[:,None];B=shrink(means.T@means/len(n),reg)
    eye=np.eye(dim)
    for _ in range(iters):
        Bi=np.linalg.solve(B,eye);Ri=np.linalg.solve(R,eye)
        expected=np.empty_like(sums);cs=np.zeros((dim,dim));ncs=np.zeros_like(cs)
        for k in np.unique(n):
            index=n==k;cov=np.linalg.solve(Bi+k*Ri,eye)
            expected[index]=sums[index]@Ri@cov
            cs+=index.sum()*cov;ncs+=index.sum()*k*cov
        B=shrink((cs+expected.T@expected)/len(n),reg)
        cross=sums.T@expected
        R=shrink((total-cross-cross.T+(expected*n[:,None]).T@expected+ncs)/len(z),reg)
    return dict(center=center,proj=proj,mu=mu,B=B,R=R)


def plda_score(p,x,i,j):
    z=norm((x-p['center'])@p['proj'])-p['mu'];B=p['B'];R=p['R'];S=B+R;T=2*B+R
    eye=np.eye(len(B));invS=np.linalg.solve(S,eye);invT=np.linalg.solve(T,eye);invR=np.linalg.solve(R,eye)
    P=invS-.5*(invT+invR);Q=.5*(invR-invT)
    constant=np.linalg.slogdet(S)[1]-.5*(np.linalg.slogdet(T)[1]+np.linalg.slogdet(R)[1])
    self_term=.5*np.sum((z@P)*z,axis=1)
    return constant+self_term[i]+self_term[j]+np.sum((z[i]@Q)*z[j],axis=1)


def controlled_pairs(y):
    rng=np.random.default_rng(20260705);target=[];non=[];seen=set()
    for speaker in sorted(set(y.tolist())):
        ids=np.where(y==speaker)[0]
        target.extend((int(ids[a]),int(ids[b])) for a in range(len(ids)-1) for b in range(a+1,len(ids)))
    for i in range(len(y)):
        candidates=np.where(y!=y[i])[0]
        chosen=candidates if len(candidates)<=20 else rng.choice(candidates,size=20,replace=False)
        for j in chosen:
            pair=tuple(sorted((i,int(j))))
            if pair not in seen:seen.add(pair);non.append(pair)
    pairs=np.asarray(target+non)
    labels=np.r_[np.ones(len(target),np.int32),np.zeros(len(non),np.int32)]
    if not len(target) or not len(non):
        raise ValueError('Validation split needs target and non-target pairs')
    return pairs[:,0],pairs[:,1],labels


class EmbeddingDataset(Dataset):
    def __init__(self,embeddings,labels):
        self.x=torch.as_tensor(embeddings,dtype=torch.float32)
        names={name:k for k,name in enumerate(sorted(set(map(str,labels))))}
        self.y=torch.tensor([names[str(label)] for label in labels],dtype=torch.long)

    def __len__(self):return len(self.x)

    def __getitem__(self,index):return self.x[index],self.y[index]


class PKBatchSampler(Sampler):
    def __init__(self,labels,p,k,batches_per_epoch,seed=0):
        self.labels=np.asarray(labels);self.p=p;self.k=k;self.batches=batches_per_epoch
        self.seed=seed;self.iteration=0
        self.by_label={label:np.where(self.labels==label)[0] for label in sorted(set(self.labels.tolist()))}
        if len(self.by_label)<p:raise ValueError(f'Need {p} training speakers')

    def __len__(self):return self.batches

    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.iteration);self.iteration+=1
        keys=np.asarray(list(self.by_label),dtype=object)
        for _ in range(self.batches):
            batch=[]
            for label in rng.choice(keys,self.p,replace=False):
                indexes=self.by_label[label]
                batch.extend(rng.choice(indexes,self.k,replace=len(indexes)<self.k).tolist())
            rng.shuffle(batch);yield batch


class WideResidualAdapter(nn.Module):
    def __init__(self,dim=192,hidden_dim=384,dropout=.40,alpha_init=.1):
        super().__init__()
        self.fc1=nn.Linear(dim,hidden_dim);self.activation=nn.ReLU()
        self.dropout=nn.Dropout(dropout);self.fc2=nn.Linear(hidden_dim,dim)
        nn.init.zeros_(self.fc2.weight);nn.init.zeros_(self.fc2.bias)
        self.alpha=nn.Parameter(torch.tensor(alpha_init,dtype=torch.float32))

    def forward(self,x):
        return x+self.alpha*self.fc2(self.dropout(self.activation(self.fc1(x))))


def supcon_loss(z,labels,temperature=.07):
    z=F.normalize(z,dim=1);logits=z@z.T/temperature
    labels=labels.view(-1,1);same=labels.eq(labels.T)
    eye=torch.eye(len(z),dtype=torch.bool,device=z.device)
    positive=same & ~eye;valid=positive.any(1)
    if not valid.any():return z.sum()*0.0
    logits=logits-logits.max(1,keepdim=True).values.detach()
    denominator=(torch.exp(logits)*(~eye)).sum(1,keepdim=True).clamp_min(1e-12)
    log_prob=logits-torch.log(denominator)
    values=(positive.float()*log_prob).sum(1)/positive.float().sum(1).clamp_min(1)
    return -values[valid].mean()


def batch_hard_triplet(z,labels,margin):
    z=F.normalize(z,dim=1);sim=z@z.T
    same=labels[:,None]==labels[None,:]
    eye=torch.eye(len(z),dtype=torch.bool,device=z.device)
    positive=same & ~eye;negative=~same
    distance=2-2*sim
    hardest_positive=distance.masked_fill(~positive,-torch.inf).max(1).values
    hardest_negative=distance.masked_fill(~negative,torch.inf).min(1).values
    valid=positive.any(1)&negative.any(1)
    return F.relu(hardest_positive[valid]-hardest_negative[valid]+margin).mean()
