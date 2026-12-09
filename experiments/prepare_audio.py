"""Optional original audio-to-embedding preparation; GPU/high-RAM Colab only.
Uses the user's existing four resource tar files. Never runs AFSC training.
"""
from pathlib import Path
import os,sys,subprocess,argparse
import paper_backend

STAGES={
 'ecapa_select':(('ECAPA-TDNN',),('Dev train','Dev validation','Dev SupCon trajectory (preferred)')),
 'res2net_xvector_select':(('Res2Net','X-Vector'),('Dev train','Dev validation','Dev SupCon trajectory (preferred)')),
 'ecapa_official':(('ECAPA-TDNN',),('Dev all','Eval','Official scores')),
 'res2net_xvector_official':(('Res2Net','X-Vector'),('Dev all','Eval','Official scores')),
}
RESOURCE_FILES=('sitw_code_package.tar','sitw_pretrained_final_ckpts_package.tar','sitw_dev_npy_package.tar','eval.tar')


def prepare(root,stages=None,allow_write=False):
    root=Path(root).resolve(); stages=list(stages or STAGES)
    if not root.is_dir():raise FileNotFoundError(root)
    for stage in stages:
        enc,roles=STAGES[stage];tab=paper_backend.inventory(root);tab=tab[tab.encoder.isin(enc)&tab.role.isin(roles)]
        if tab.exists.all():print('SKIP (all inputs already exist):',stage,flush=True);continue
        print(tab[~tab.exists].to_string(index=False),flush=True)
        if not allow_write:
            raise RuntimeError('This stage writes to the original cache/result directories. Set ALLOW_WRITE_SOURCE_CACHE=True only after preserving old files, or use a separate SITW resource directory.')
        required=[root/f for f in RESOURCE_FILES];missing=[str(p) for p in required if not p.is_file()]
        if missing:raise FileNotFoundError('Missing original resource packages: '+str(missing))
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Audio extraction requires a GPU runtime.')
        env=os.environ.copy();env['SITW_DRIVE_ROOT']=str(root);env['PYTHONUNBUFFERED']='1'
        script=Path(__file__).resolve().parent/'audio'/f'{stage}.py'
        print('Running',stage,flush=True)
        # Separate processes prevent the two original global namespaces and GPU
        # allocations from interfering with one another.
        subprocess.run([sys.executable,'-u',str(script)],env=env,check=True)
        tab=paper_backend.inventory(root);tab=tab[tab.encoder.isin(enc)&tab.role.isin(roles)]
        if not tab.exists.all():raise RuntimeError('Missing outputs after '+stage+'\n'+tab[~tab.exists].to_string(index=False))
    return paper_backend.inventory(root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--stages',nargs='+',choices=STAGES);p.add_argument('--allow-write-source-cache',action='store_true');a=p.parse_args();print(prepare(a.root,a.stages,a.allow_write_source_cache).to_string(index=False))
