"""Extract all six systems and write the exact NPZ schemas required by run.py.
Uses the teacher's selection/final chunk rules; streaming rather than RAM cache.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from sitw_embedding_utils import build_config,build,load_encoder,extract_one
SYSTEMS={'ECAPA-TDNN':'Ecapa','Res2Net':'Res2net','X-Vector':'TDNN'}
ROLES=('Dev_Train','Dev_Validation','Dev_All','Eval')


def discover(root,name):
    hits=[p for p in root.rglob('*') if p.is_file() and p.name.lower()==name.lower()]
    if len(hits)!=1:raise ValueError(f'Expected one {name} under {root}, found {len(hits)}')
    return hits[0]


def write_npz(path,enc,role,table,x):
    ids=table.ID.to_numpy(dtype=str)
    if role=='Eval':
        if enc=='ECAPA-TDNN':data=dict(embs=x,utt_ids=ids,chunk_seconds=np.float32(30),chunk_hop_seconds=np.float32(30),chunk_min_seconds=np.float32(2))
        else:data=dict(embeddings=x,labels_or_ids=ids,audio_mode='fixed_30s_end_aligned_chunk_mean')
    elif role=='Dev_All' and enc!='ECAPA-TDNN':
        data=dict(embeddings=x,labels_or_ids=table.spk.to_numpy(dtype=str),utt_ids=ids,audio_mode='fixed_30s_end_aligned_chunk_mean')
    else:data=dict(embs=x,spks=table.spk.to_numpy(dtype=str),paths=ids.astype(str))
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True,help='Unpacked Release CKPT/YAML tree')
    p.add_argument('--manifests',type=Path,default=ROOT/'data/manifests')
    p.add_argument('--out',type=Path,default=ROOT/'data/SITW_Embeddings')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dev-only',action='store_true',help='Generate only the 18 Dev NPZ files')
    p.add_argument('--encoder',choices=list(SYSTEMS));p.add_argument('--feature',choices=['MFCC','FBank'])
    a=p.parse_args(); roles=ROLES[:-1] if a.dev_only else ROLES
    tables={r:pd.read_csv(a.manifests/(r+'.csv'),dtype=str) for r in roles}
    for enc,suffix in SYSTEMS.items():
        if a.encoder and enc!=a.encoder:continue
        for feat in ['MFCC','FBank']:
            if a.feature and feat!=a.feature:continue
            name=('MFCC' if feat=='MFCC' else 'Fbank')+'+'+suffix
            cfg=build_config(str(discover(a.models,name+'_config.yaml')))
            model=load_encoder(cfg,discover(a.models,name+'_model.ckpt')).to(a.device).eval()
            feature=build('feature_extractor',cfg)
            for role in roles:
                table=tables[role]; pad=not(enc=='ECAPA-TDNN' and role in ('Dev_Train','Dev_Validation'))
                dest=a.out/'01_MFCC_FBank'/enc/feat/f'{enc}_{feat}_{role}.npz'
                if dest.exists():raise FileExistsError(f'{dest}: use a clean output directory')
                x=[]
                for n,r in enumerate(table.itertuples(),1):
                    x.append(extract_one(r.path,model,feature,a.device,pad))
                    if n%100==0:print(enc,feat,role,n,len(table),flush=True)
                write_npz(dest,enc,role,table,np.stack(x));print(dest,flush=True)
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
