"""Read-only SITW audit and ECAPA/FBank statistical-backend pilot.
No encoder inference; no original audio extraction from tar; no writes to old results.
"""
from pathlib import Path
from contextlib import contextmanager
from collections import defaultdict
import io, json, tarfile, re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

ECAPA = 'final_all_dev_mfcc_fbank_afsc_a100_shared_numpy_afsc_crop_features'
MODE = 'fixed_30s_end_aligned_shared_numpy'
OTHER = 'final_test_res2net_xvector_fixed_afsc_selected_adapters'
METHODS = ('baseline','zscore','adapter','fusion')

def check(ok, msg):
    if not ok: raise ValueError(msg)

def metrics(s, y):
    s=np.asarray(s,dtype=np.float64); y=np.asarray(y,dtype=np.int32)
    check(s.ndim==1 and s.shape==y.shape and np.isfinite(s).all(), 'Bad scores/labels')
    check(set(np.unique(y))=={0,1}, 'Invalid binary labels')
    fpr,tpr,_=roc_curve(y,s,pos_label=1)
    fnr=1-tpr; i=int(np.nanargmin(abs(fpr-fnr)))
    return dict(eer_pct=float(50*(fpr[i]+fnr[i])), minDCF=float(np.min(fnr+99*fpr)))

def official_counts(y):
    y=np.asarray(y)
    check(y.shape==(721788,) and np.all(np.isin(y,[0,1])) and y.sum()==3658,
          'Expected official 3658 target / 718130 nontarget trials')

def read_scores(root, encoder, feat):
    if encoder=='ECAPA-TDNN':
        r=root/ECAPA/'results'/MODE
        pre=r/'pre_finetuning'/feat/'test_1_pre_scores.npz'
        post=r/'post_finetuning'/feat/'test_2_post_scores.npz'
        with np.load(pre,allow_pickle=False) as a, np.load(post,allow_pickle=False) as b:
            y=a['labels']; official_counts(y)
            check(np.array_equal(y,b['labels']), 'Pre/post label mismatch')
            check(np.array_equal(a['utt_ids'],b['utt_ids']), 'Pre/post utterance mismatch')
            check(np.allclose(a['zscore_scores'],b['zscore_scores'],atol=1e-6,rtol=0), 'Pre/post zscore mismatch')
            s=[a['baseline_scores'],b['zscore_scores'],b['adapter_scores'],b['fusion_scores']]
            src=[str(pre),str(post),str(post),str(post)]
    else:
        slug={'Res2Net':'res2net','X-Vector':'xvector'}[encoder]
        p=root/OTHER/slug/'results'/feat/'official_eval_scores.npz'
        with np.load(p,allow_pickle=False) as a:
            y=a['labels']; official_counts(y)
            check(np.allclose(a['pretrained_zscore_scores'],a['selected_zscore_scores'],atol=1e-6,rtol=0), 'Fixed encoder zscore mismatch')
            s=[a['baseline_scores'],a['selected_zscore_scores'],a['adapter_scores'],a['fusion_scores']]
            src=[str(p)]*4
    check(np.allclose(s[3],.5*s[1]+.5*s[2],atol=1e-6,rtol=0), 'Fusion mismatch')
    return y,s,src

def audit_scores(root, out):
    rows=[]; errors=[]; ref_y=None
    for enc in ('ECAPA-TDNN','Res2Net','X-Vector'):
      for feat in ('mfcc','fbank'):
        try:
            y,s,src=read_scores(root,enc,feat)
            if ref_y is None: ref_y=y
            check(np.array_equal(y,ref_y), 'Label vector differs across systems')
            m=[metrics(v,y) for v in s]
            rows += [dict(encoder=enc,feature=feat,method=k,**v,source=p,status='verified_against_saved_scores') for k,v,p in zip(METHODS,m,src)]
        except Exception as e:
            errors.append(dict(encoder=enc,feature=feat,error=repr(e)))
            print(enc,feat,'NOT VERIFIED:',repr(e))
    df=pd.DataFrame(rows,columns=['encoder','feature','method','eer_pct','minDCF','source','status'])
    df.to_csv(out/'existing_metrics.csv',index=False)
    pd.DataFrame(errors,columns=['encoder','feature','error']).to_csv(out/'existing_metrics_errors.csv',index=False)
    print(df[['encoder','feature','method','eer_pct','minDCF']].to_string(index=False))
    return df

@contextmanager
def archive(path):
    # Uncompressed tar uses seeks; only requested headers/text are read.
    with tarfile.open(path,'r:*') as t:
        members=[m for m in t.getmembers() if m.isfile()]
        yield t,members

def one_member(members, suffix):
    hits=[m for m in members if m.name.lstrip('./').endswith(suffix)]
    check(len(hits)==1, f'Expected exactly one {suffix}: {[m.name for m in hits]}')
    return hits[0]

def mono_samples(shape):
    if len(shape)==1: n=shape[0]
    elif len(shape)==2: n=shape[0] if shape[0]>shape[1] and shape[1]<=8 else shape[1]
    else: raise ValueError('Bad waveform shape '+str(shape))
    check(n>0,'Empty audio'); return int(n)

def npy_header_samples(f):
    ver=np.lib.format.read_magic(f)
    # v1/v2/v3 headers contain exact array shape; no payload read.
    if ver==(1,0):
        shape,_,dtype=np.lib.format.read_array_header_1_0(f)
    elif ver==(2,0):
        shape,_,dtype=np.lib.format.read_array_header_2_0(f)
    elif ver==(3,0):
        import ast, struct
        size=struct.unpack('<I',f.read(4))[0]
        check(size<=100000,'NPY header too large')
        header=ast.literal_eval(f.read(size).decode('utf-8'))
        shape=header['shape']; dtype=np.dtype(header['descr'])
    else: raise ValueError('Unsupported NPY header version '+str(ver))
    check(np.issubdtype(dtype,np.number),'Non-numeric waveform')
    return mono_samples(shape)

def dev_table(root,out):
    local_csv=Path('/content/data/sitw_dev_finetune/train_npy.csv')
    local_audio=Path('/content/SITW/dev_npy/audio')
    p=root/'sitw_dev_npy_package.tar'
    def prepare(raw):
        check({'spk','path'}<=set(raw.columns),'Missing spk/path columns')
        check(not raw[['spk','path']].isna().any().any(),'Missing Dev label or path')
        check(raw.groupby('path').spk.nunique().max()==1,'Conflicting speakers per path')
        d=raw[['spk','path']].drop_duplicates('path').copy()
        d['utt_id']=d.path.map(lambda x:Path(x).stem)
        check(d.utt_id.is_unique,'Duplicate utterance stems in Dev CSV')
        check(len(d)==1958 and d.spk.nunique()==119,'Dev counts differ from original run')
        return d
    if local_csv.is_file() and local_audio.is_dir():
        raw=pd.read_csv(local_csv,dtype={'spk':str,'path':str}); d=prepare(raw)
        def count(row):
            q=local_audio/Path(row.path).name
            with q.open('rb') as f: return npy_header_samples(f)
        d['samples']=[count(r) for r in d.itertuples()]
        source=str(local_csv)
    else:
        with archive(p) as (t,ms):
            csv=one_member(ms,'data/sitw_dev_finetune/train_npy.csv')
            raw=pd.read_csv(t.extractfile(csv),dtype={'spk':str,'path':str}); d=prepare(raw)
            files=defaultdict(list)
            for m in ms:
                if '/dev_npy/audio/' in '/'+m.name and m.name.endswith('.npy'):
                    files[Path(m.name).name].append(m)
            ns=[]
            for j,r in enumerate(d.itertuples()):
                hits=files[Path(r.path).name]; check(len(hits)==1,'Missing/ambiguous NPY: '+r.path)
                with t.extractfile(hits[0]) as f: ns.append(npy_header_samples(f))
                if (j+1)%250==0: print('Dev NPY headers',j+1,'/',len(d),flush=True)
            d['samples']=ns; source=f'{p}:{csv.name}'
    d['seconds']=d.samples/16000.0; d['source']=source
    d.to_csv(out/'dev_utterances.csv',index=False)
    print('Dev CSV columns:',list(raw.columns))
    print('Dev: ',len(d),'files,',d.spk.nunique(),'speakers,',d.seconds.sum()/3600,'hours (original stored NPY)')
    return d,raw

def protocol_name(name):
    n=Path(name).name.lower()
    return bool(re.fullmatch(r'(?:enroll-(?:core|assist|assistclean)|(?:core|assist|assistclean)-(?:core|multi))\.lst',n))

def collect_protocol(root, split):
    # Exact official file names only, never derive category from random utterance IDs.
    texts={}; inventory=[]; audio_ids=set()
    def add(name,content,src):
        n=Path(name).name.lower()
        if n in texts: check(texts[n]==content, 'Conflicting official list: '+n)
        texts[n]=content; inventory.append((src,name))
    local_dirs=[Path('/content')/split,root/split,root/'SITW'/split,Path('/content/SITW')/split]
    for d in local_dirs:
        if not d.is_dir(): continue
        for f in d.rglob('*'):
            if not f.is_file(): continue
            if protocol_name(f.name): add(f.name,f.read_text(encoding='utf-8-sig'),str(f))
            elif f.suffix.lower()=='.flac': audio_ids.add(f.stem)
            elif f.suffix.lower() in ('.csv','.txt','.lst','.tsv','.key','.rttm'):
                inventory.append((str(d),str(f.relative_to(d))))
    # Dev NPY package may not contain original protocol. Try dev.tar, then NPY package if needed.
    archive_names=[root/f'{split}.tar',root/f'{split}.tar.gz',root/f'{split}.tgz']
    if split=='dev' and not texts and not any(p.is_file() for p in archive_names):
        # inspect package list only if no restored official data; avoids extracting audio.
        archive_names.append(root/'sitw_dev_npy_package.tar')
    # Eval tar needed if either protocol or audio inventory missing.
    if not texts or (split=='eval' and not audio_ids):
        for p in archive_names:
            if not p.is_file(): continue
            with archive(p) as (t,ms):
                for m in ms:
                    if protocol_name(m.name):
                        add(m.name,t.extractfile(m).read().decode('utf-8-sig'),str(p))
                    elif m.name.lower().endswith('.flac'): audio_ids.add(Path(m.name).stem)
                    elif Path(m.name).suffix.lower() in ('.csv','.txt','.lst','.tsv','.key','.rttm'):
                        inventory.append((str(p),m.name))
            if texts: break
    return texts,inventory,audio_ids

def protocol_rows(text,ncols=None):
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'): continue
        p=line.split()
        if ncols is not None: check(len(p)==ncols,'Unexpected protocol line: '+line[:100])
        else: check(len(p)>=2,'Unexpected enrollment line: '+line[:100])
        yield p

def categorize_dev(d,raw,texts,out):
    cats={c:set() for c in ('Core','Multi','Assist')}
    for name,text in texts.items():
        if name.startswith('enroll-'):
            cat='Core' if name=='enroll-core.lst' else 'Assist'
            cats[cat].update(Path(p[1]).stem for p in protocol_rows(text))
        else:
            cat='Core' if name.endswith('-core.lst') else 'Multi'
            cats[cat].update(Path(p[1]).stem for p in protocol_rows(text,3))
    # A CSV may already contain explicit type labels. Do not guess from free text.
    cols=[c for c in raw.columns if c.lower() in ('condition','category','segment_type','audio_type','type')]
    csv_cat=[]
    for c in cols:
        norm=raw[c].astype(str).str.strip().str.lower()
        if set(norm.unique())<={'core','multi','assist','assistclean'}:
            csv_cat.append(c)
            for cat in cats:
                names={'assist','assistclean'} if cat=='Assist' else {cat.lower()}
                cats[cat].update(raw.loc[norm.isin(names),'path'].map(lambda x:Path(x).stem))
    for c,ids in cats.items(): d[c]=d.utt_id.isin(ids)
    d['membership']=d.apply(lambda r:'+'.join(c for c in cats if r[c]) or 'Unclassified',axis=1)
    d.to_csv(out/'dev_utterances.csv',index=False)
    rows=[]
    for c in cats:
        q=d[d[c]]
        # A zero without category evidence is unknown, not a measured zero.
        has_evidence=bool(texts or csv_cat)
        rows.append(dict(group=c,kind='overlap_allowed' if has_evidence else 'metadata_unavailable',utterances=len(q) if has_evidence else None,speakers=q.spk.nunique() if has_evidence else None,hours=q.seconds.sum()/3600 if has_evidence else None))
    for c,q in d.groupby('membership'):
        rows.append(dict(group=c,kind='exclusive_membership',utterances=len(q),speakers=q.spk.nunique(),hours=q.seconds.sum()/3600))
    rows.append(dict(group='ALL',kind='unique_utterances',utterances=len(d),speakers=d.spk.nunique(),hours=d.seconds.sum()/3600))
    df=pd.DataFrame(rows)
    df.to_csv(out/'dev_duration_summary.csv',index=False)
    status={'lists':sorted(texts),'explicit_csv_category_columns':csv_cat,'unclassified':int((d.membership=='Unclassified').sum()),'note':'Protocol membership can overlap. No category is assigned based on random filename. If Unclassified > 0, category totals are incomplete; audio duration is file duration, not VAD/POI-only speech.'}
    (out/'dev_category_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(df.to_string(index=False)); print(status)
    return df

def eval_trials(root,out,texts=None,audio_ids=None):
    if texts is None:
        texts,inv,audio_ids=collect_protocol(root,'eval')
        pd.DataFrame(inv,columns=['source','file']).to_csv(out/'eval_metadata_inventory.csv',index=False)
    check('enroll-core.lst' in texts and 'core-core.lst' in texts,'Missing official Eval core lists')
    model_to_utt={}
    for p in protocol_rows(texts['enroll-core.lst'],2):
        u=Path(p[1]).stem
        check(p[0] not in model_to_utt or model_to_utt[p[0]]==u,'Ambiguous core enrollment')
        model_to_utt[p[0]]=u
    trial=[]
    for p in protocol_rows(texts['core-core.lst'],3):
        check(p[2] in ('tgt','imp','nontgt','target','nontarget'),'Unknown key label: '+p[2])
        trial.append((p[0],model_to_utt[p[0]],Path(p[1]).stem,int(p[2] in ('tgt','target'))))
    t=pd.DataFrame(trial,columns=['model_id','enroll_utt','test_utt','label']); official_counts(t.label.to_numpy())
    required=set(t.enroll_utt)|set(t.test_utt)
    if audio_ids:
        check(len(audio_ids)==2883,'Eval archive audio count differs from original')
        check(required<=audio_ids,'Official trial audio missing from Eval archive')
    stat=dict(all_eval_audio_files=len(audio_ids) if audio_ids else None,official_trial_audio_files=len(required),enrollment_models=int(t.model_id.nunique()),enrollment_utterances=int(t.enroll_utt.nunique()),test_utterances=int(t.test_utt.nunique()),target=int(t.label.sum()),nontarget=int((1-t.label).sum()),published_eval_poi=180,actual_poi_count=None)
    # Core audio contains one target person. Positive trials give equivalence
    # constraints; negative trials give inequality constraints. Only claim an
    # exact count if every pair of positive components is known to be distinct.
    uid={u:k for k,u in enumerate(sorted(required))}; parent=list(range(len(uid)))
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    for a,b in t.loc[t.label==1,['enroll_utt','test_utt']].itertuples(index=False,name=None):
        a,b=find(uid[a]),find(uid[b]); parent[b]=a
    component={u:find(k) for u,k in uid.items()}; ncomp=len(set(component.values()))
    neg=set(); conflicts=0
    for a,b in t.loc[t.label==0,['enroll_utt','test_utt']].itertuples(index=False,name=None):
        a,b=component[a],component[b]
        if a==b: conflicts+=1
        else: neg.add((min(a,b),max(a,b)))
    possible=ncomp*(ncomp-1)//2
    stat.update(core_positive_components=ncomp,core_component_pairs_with_negative_witness=len(neg),core_component_pairs_total=possible,negative_inside_positive_component=conflicts)
    if not conflicts and len(neg)==possible:
        stat['actual_poi_count']=ncomp
        stat['poi_source']='exact from core-core trial constraints, conditional on official target/nontarget labels reflecting real POIs'
    return t,stat,required

def audit_data(root,out,eval_poi_csv=None):
    # Separate blocks allow Eval results even if Dev metadata absent (or vice versa).
    try:
        d,raw=dev_table(root,out)
        texts,inv,_=collect_protocol(root,'dev')
        pd.DataFrame(inv,columns=['source','file']).to_csv(out/'dev_metadata_inventory.csv',index=False)
        categorize_dev(d,raw,texts,out)
    except Exception as e:
        print('Dev audit incomplete:',repr(e))
        (out/'dev_audit_error.txt').write_text(repr(e),encoding='utf-8')
    try:
        t,stat,required=eval_trials(root,out)
        if eval_poi_csv:
            # User-provided verified original POI mapping, not Kaldi trial model IDs.
            p=Path(eval_poi_csv); m=pd.read_csv(p,dtype=str)
            check({'utt_id','spk'}<=set(m.columns),'POI CSV must have utt_id,spk')
            m['utt_id']=m.utt_id.map(lambda v:Path(v).stem)
            check(not m[['utt_id','spk']].isna().any().any(),'Missing POI label')
            check(m.groupby('utt_id').spk.nunique().max()==1,'Conflicting POI mapping for core audio')
            check(required<=set(m.utt_id),'POI CSV does not cover all official core-core utterances')
            mapping=m.drop_duplicates('utt_id').set_index('utt_id').spk
            observed=(t.enroll_utt.map(mapping).to_numpy()==t.test_utt.map(mapping).to_numpy()).astype(int)
            check(np.array_equal(observed,t.label.to_numpy()),'POI mapping conflicts with core-core target/nontarget labels')
            stat['actual_poi_count']=int(m[m.utt_id.isin(required)].spk.nunique())
            stat['poi_source']=str(p)
        elif stat['actual_poi_count'] is None:
            stat['poi_note']='180 is literature count for full Eval, not a verified local unique-person count. Positive components alone are not an exact POI count; see metadata inventory.'
        (out/'eval_summary.json').write_text(json.dumps(stat,indent=2),encoding='utf-8'); print(stat)
    except Exception as e:
        print('Eval audit incomplete:',repr(e))
        (out/'eval_audit_error.txt').write_text(repr(e),encoding='utf-8')

# -------- Optional ECAPA/FBank backend pilot --------
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def cosine(z,i,j):
    z=norm(np.asarray(z,np.float64)); gram=z@z.T
    return gram[i,j]

def within(x,y):
    r=np.vstack([v-v.mean(axis=0) for s in np.unique(y) for v in [x[y==s]]])
    return r.T@r/len(x)

def shrink(s,a):
    scale=max(np.trace(s)/len(s),1e-12)
    return (1-a)*(s+s.T)/2+a*scale*np.eye(len(s))

def fit_lda(x,y,a):
    mu=x.mean(axis=0); v,q=eigh(shrink(within(x,y),a))
    floor=max(v[-1]*1e-8,1e-12)
    w=(q*(1/np.sqrt(np.maximum(v,floor))))@q.T
    return mu,w

def plda_fit(x,y,dim,reg,iters=30):
    # PCA -> length normalization -> fixed empirical mean -> two-covariance EM.
    center=x.mean(axis=0); z=x-center
    _,q=eigh(z.T@z/len(z)); proj=q[:,-dim:]
    z=norm(z@proj); mu=z.mean(axis=0); z=z-mu
    groups=[z[y==s] for s in np.unique(y)]
    n=np.array([len(g) for g in groups]); sums=np.stack([g.sum(axis=0) for g in groups])
    total=z.T@z; R=shrink(within(z,y),reg)
    means=sums/n[:,None]; B=shrink(means.T@means/len(n),reg)
    eye=np.eye(dim)
    for _ in range(iters):
        Bi=np.linalg.solve(B,eye); Ri=np.linalg.solve(R,eye)
        # Vectorized over distinct observation counts, not individual inverse calls.
        E=np.empty_like(sums); cs=np.zeros((dim,dim)); ncs=np.zeros_like(cs)
        for k in np.unique(n):
            idx=n==k; C=np.linalg.solve(Bi+k*Ri,eye)
            E[idx]=sums[idx]@Ri@C
            cs+=idx.sum()*C; ncs+=idx.sum()*k*C
        B=shrink((cs+E.T@E)/len(n),reg)
        cross=sums.T@E
        R=shrink((total-cross-cross.T+(E*n[:,None]).T@E+ncs)/len(z),reg)
    return dict(center=center,proj=proj,mu=mu,B=B,R=R)

def plda_score(p,x,i,j):
    z=norm((x-p['center'])@p['proj'])-p['mu']; B=p['B']; R=p['R']; S=B+R; T=2*B+R
    # Orthogonal sum/difference change of coordinates for joint Gaussian LLR.
    I=np.eye(len(B)); invS=np.linalg.solve(S,I); invT=np.linalg.solve(T,I); invR=np.linalg.solve(R,I)
    P=invS-.5*(invT+invR); Q=.5*(invR-invT)
    const=np.linalg.slogdet(S)[1]-.5*(np.linalg.slogdet(T)[1]+np.linalg.slogdet(R)[1])
    self_term=.5*np.sum((z@P)*z,axis=1); gram=(z@Q)@z.T
    return const+self_term[i]+self_term[j]+gram[i,j]

def controlled_pairs(y):
    rng=np.random.default_rng(20260705); target=[]; non=[]; seen=set()
    for s in sorted(set(y.tolist())):
        ids=np.where(y==s)[0]
        target.extend((int(ids[a]),int(ids[b])) for a in range(len(ids)-1) for b in range(a+1,len(ids)))
    for i in range(len(y)):
        cand=np.where(y!=y[i])[0]
        chosen=cand if len(cand)<=20 else rng.choice(cand,size=20,replace=False)
        for j in chosen:
            pair=tuple(sorted((i,int(j))))
            if pair not in seen: seen.add(pair); non.append(pair)
    a=np.asarray(target+non); labels=np.r_[np.ones(len(target),np.int32),np.zeros(len(non),np.int32)]
    return a[:,0],a[:,1],labels

def load_dev_cache(path):
    # These are the user's original, trusted NPZ files with object arrays of paths/labels.
    with np.load(path,allow_pickle=True) as a:
        x=np.array(a['embs'],dtype=np.float64); y=a['spks'].astype(str); paths=a['paths'].astype(str)
    check(x.shape==(len(y),192) and len(paths)==len(y) and np.isfinite(x).all(),'Bad Dev cache '+str(path))
    ids=np.array([Path(v).stem for v in paths]); check(len(set(ids))==len(ids),'Duplicate Dev IDs')
    return x,y,ids

def backend_pilot(root,out):
    valroot=root/'exp'/'speaker50_wide384_finetune_afsc_duration'/'cache'
    cache=root/ECAPA/'cache'/MODE
    xt,yt,it=load_dev_cache(valroot/'fbank_train_embeddings.npz')
    xv,yv,iv=load_dev_cache(valroot/'fbank_eval_embeddings.npz')
    xa,ya,ia=load_dev_cache(cache/'pretrained_fbank_all_dev_embeddings.npz')
    check((len(xt),len(xv),len(xa))==(992,354,1958),'Dev cache counts differ from original')
    check((len(set(yt)),len(set(yv)),len(set(ya)))==(60,59,119) and not set(yt)&set(yv),'Speaker split mismatch')
    lookup=dict(zip(ia,ya)); check(all(lookup.get(u)==s for u,s in zip(np.r_[it,iv],np.r_[yt,yv])),'Selection/final cache labels mismatch')
    vi,vj,vy=controlled_pairs(yv); check((int(vy.sum()),len(vy)-int(vy.sum()))==(885,6871),'Validation pair count mismatch')
    val_baseline=metrics(cosine(xv,vi,vj),vy)
    print('Validation baseline:',val_baseline)
    rows=[]; best={}
    with threadpool_limits(limits=2):
        # Select only on speaker-disjoint Dev; fixed grid before opening Eval embeddings.
        for a in (.001,.01,.05,.1,.25,.5):
            mu,w=fit_lda(xt,yt,a); m=metrics(cosine((xv-mu)@w,vi,vj),vy)
            rows.append(dict(method='LDA',dim=192,reg=a,**m))
        for d in (16,32,48):
            for a in (.01,.05,.1):
                p=plda_fit(xt,yt,d,a); m=metrics(plda_score(p,xv,vi,vj),vy)
                rows.append(dict(method='PLDA',dim=d,reg=a,**m))
        table=pd.DataFrame(rows); table.to_csv(out/'backend_dev_selection.csv',index=False)
        for method in ('LDA','PLDA'):
            r=table[table.method==method].sort_values(['eer_pct','minDCF','dim','reg']).iloc[0]
            best[method]={'dim':int(r.dim),'reg':float(r.reg),'dev_eer_pct':float(r.eer_pct),'dev_minDCF':float(r.minDCF)}
        (out/'backend_selected.json').write_text(json.dumps(best,indent=2),encoding='utf-8'); print('Selected on Dev:',best)
        # Only now load official Eval data/scores; never change the selected settings.
        with np.load(cache/f'pretrained_fbank_sitw_eval_{MODE}.npz',allow_pickle=False) as a:
            xe=np.asarray(a['embs'],dtype=np.float64); ids=a['utt_ids'].astype(str)
        check(xe.shape==(2883,192) and len(set(ids))==2883,'Eval cache mismatch')
        trials,_,_=eval_trials(root,out); index={u:i for i,u in enumerate(ids)}
        i=np.array([index[u] for u in trials.enroll_utt]); j=np.array([index[u] for u in trials.test_utt]); y=trials.label.to_numpy()
        old_y,old_scores,_=read_scores(root,'ECAPA-TDNN','fbank')
        check(np.array_equal(y,old_y),'Official key label/order mismatch')
        check(np.allclose(cosine(xe,i,j),old_scores[0],atol=2e-6,rtol=0),'Official baseline score vector mismatch')
        mu,w=fit_lda(xa,ya,best['LDA']['reg']); ls=cosine((xe-mu)@w,i,j)
        p=plda_fit(xa,ya,best['PLDA']['dim'],best['PLDA']['reg']); ps=plda_score(p,xe,i,j)
        np.savez_compressed(out/'ecapa_fbank_backend_models.npz',lda_mu=mu,lda_w=w,**{'plda_'+k:v for k,v in p.items()})
        np.savez_compressed(out/'ecapa_fbank_backend_scores.npz',labels=y,lda_scores=ls,plda_scores=ps,utt_ids=ids,enroll_idx=i,test_idx=j)
        result=pd.DataFrame([dict(method=k,**metrics(v,y)) for k,v in zip(METHODS+('LDA','PLDA'),old_scores+[ls,ps])])
        result.to_csv(out/'ecapa_fbank_backend_eval.csv',index=False); print(result.to_string(index=False))
    return result
