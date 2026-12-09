"""Single entry point for the seven paper experiments. Legacy names are internal.
No audio inference here. Reuse original caches; all writes go to the selected output root.
"""
from pathlib import Path
import argparse, json, shutil, zipfile, sys
import pandas as pd
import bao_sitw_audit as audit
import bao_sitw_combinations as base
import bao_sitw_next as nextmod
import bao_sitw_complete as complete_mod
import bao_sitw_losses as losses_mod
import bao_sitw_final as final_mod
from bao_sitw_architecture import run_plain_mlp_Q
from bao_sitw_control import run_R
import paper_backend as backend

EXPERIMENTS={1:('backend','V'),2:('A','I','G','M','N','V','R119'),3:('G','O','P','AC','Rall'),4:('K','L','Q'),5:('S','T','U','V','W','X','Y','Z','AA'),6:('G','H','M','N','AF'),7:('AB','AG')}
LOSS_TAG={k:v for k,v in losses_mod.TAGS.items()}  # objective -> tag
TAG_TO_LOSS={v:k for k,v in LOSS_TAG.items()}
DEPS={'A':('backend',),'G':('A',),'H':('A',),'I':('A',),'M':('A',),'N':('A',),
      'O':('A',),'P':('O',),'AC':('P','V'),'R119':('M','N'),'Rall':('P','M','N'),
      'K':('A',),'L':('A',),'Q':('K','L','H'),'AF':('V','AA'),'AG':('AB','V','AA')}
DEPS.update({tag:('A',) for tag in TAG_TO_LOSS})
EXPECTED={(enc,feat) for enc,feat,slug in base.CONDITIONS}


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


class PaperExperiments:
    def __init__(self,root,out=None,device=None):
        self.root=Path(root).expanduser().resolve()
        self.out=Path(out or self.root/'domain_adaptation_paper_20261129').expanduser().resolve()
        require(self.root.is_dir(),f'Missing SITW root: {self.root}')
        require(self.out!=self.root,'Choose a separate output directory')
        self.out.mkdir(parents=True,exist_ok=True)
        self.device=device
        self._objects={}; self.done=set()
        self.markers=self.out/'paper_completion'; self.markers.mkdir(exist_ok=True)
        provenance=self.out/'paper_run_config.json'; cfg={'source_root':str(self.root),'protocol':'SITW paper 20261129 / original recorded split and implementation','device':str(device or 'auto')}
        if provenance.exists():require(json.loads(provenance.read_text())==cfg,'Existing output configuration differs. Use another output directory.')
        else:provenance.write_text(json.dumps(cfg,indent=2))
        p=self.out/'combinations_v1'/'F_subsets.json';p.parent.mkdir(exist_ok=True)
        recorded=Path(__file__).with_name('F_subsets.json').read_bytes()
        if p.exists():require(json.loads(p.read_text())==json.loads(recorded),'Existing speaker subsets differ from the paper')
        else:p.write_bytes(recorded)

    def import_previous(self,source):
        """Optional copy of old computed artifacts into the separate output directory.
        Never overwrite either source files or already existing new-run files.
        CSV-only archives are not valid checkpoint sources.
        """
        source=Path(source).resolve()
        require(source.is_dir() and source!=self.out,'Choose an existing, different old output directory')
        require((source/'all6_backend_eval.csv').is_file() and all((source/f'{slug}_{feat}_backend_scores.npz').is_file() for enc,feat,slug in base.CONDITIONS),'Old output is missing full statistical scores; do not import CSV-only reference results')
        wanted={
            'combinations_v1':('A_', 'D_LDA_PLDA_', 'F_subsets.json'),
            'combinations_v2':('G_', 'H_', 'I_LDA_then_PLDA_', 'K_', 'L_','original_dev_'),
            'combinations_v3':('M_', 'N_', 'O_', 'P_', 'config.json'),
            'combinations_v4_plain_mlp':('Q_', 'config.json'),
            'combinations_v5_losses':('S_', 'T_', 'U_', 'V_', 'W_', 'X_', 'Y_', 'Z_', 'AA_', 'AB_', 'protocol.json'),
            'combinations_v5_baseline_control':('R_',),
            'combinations_v6_final':('AC_', 'AF_', 'AG_', 'protocol.json'),
        }
        # Require the recorded speaker subset list before importing its results.
        require(json.loads((source/'combinations_v1/F_subsets.json').read_text())==json.loads((self.out/'combinations_v1/F_subsets.json').read_text()),'Old speaker subsets differ')
        entries=[]
        for f in source.iterdir():
            if f.is_file() and (f.name.startswith(('backend_', 'all6_backend_', 'existing_metrics')) or '_backend_' in f.name) and f.suffix in ('.csv','.json','.npz'):
                entries.append(f)
        for name,prefix in wanted.items():
            q=source/name
            if q.is_dir():entries.extend(f for f in q.iterdir() if f.is_file() and f.name.startswith(prefix) and f.suffix in ('.csv','.json','.npz','.pt'))
        # The old D pilot is optional. Do not import its score without its selection.
        if not (source/'combinations_v1/D_LDA_PLDA_selected.json').is_file():
            entries=[f for f in entries if not f.name.startswith('D_LDA_PLDA_')]
        total=0;count=0
        for f in entries:
            target=self.out/f.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                tmp=target.with_name(target.name+'.importing');shutil.copy2(f,tmp);tmp.replace(target);total+=f.stat().st_size;count+=1
        print('Imported',count,'files,',round(total/2**30,3),'GiB. Existing files unchanged.',flush=True)
        return count

    def inventory(self):
        tab=backend.inventory(self.root);tab.to_csv(self.out/'input_inventory.csv',index=False);return tab

    @property
    def combo(self):
        if 'combo' not in self._objects:self._objects['combo']=base.Experiments(self.root,self.out,audit,self.device)
        return self._objects['combo']
    @property
    def nxt(self):
        if 'nxt' not in self._objects:self._objects['nxt']=nextmod.NextExperiments(self.root,self.out,audit,base,self.device)
        return self._objects['nxt']
    @property
    def complete(self):
        if 'complete' not in self._objects:self._objects['complete']=complete_mod.CompleteExperiments(self.nxt,save_eval_scores=False)
        return self._objects['complete']
    @property
    def losses(self):
        if 'losses' not in self._objects:self._objects['losses']=losses_mod.LossExperiments(self.nxt)
        return self._objects['losses']
    @property
    def final(self):
        if 'final' not in self._objects:self._objects['final']=final_mod.FinalExperiments(self.nxt,losses_mod)
        return self._objects['final']

    def _table_path(self,tag):
        p=self.out
        if tag=='backend':return p/'all6_backend_eval.csv'
        if tag=='A':return p/'combinations_v1/A_all6_eval.csv'
        names={'G':'G_LDA_PLDA_fusion','H':'H_PLDA_Adapter_fusion','I':'I_LDA_then_PLDA','K':'K_Shetty_GLU','L':'L_residual_GLU'}
        if tag in names:return p/'combinations_v2'/f'{names[tag]}_all6_eval.csv'
        if tag in ('M','N'):return p/'combinations_v3'/({'M':'M_LDA_Adapter_standardized','N':'N_triple_fusion'}[tag]+'_all6_eval.csv')
        if tag in ('O','P'):return p/'combinations_v3'/({'O':'O_few_classical','P':'P_few_adapter'}[tag]+'_runs.csv')
        if tag in ('AC','AF','AG'):return p/'combinations_v6_final'/f'{tag}_{"runs" if tag=="AC" else "all6_eval"}.csv'
        if tag=='Q':return p/'combinations_v4_plain_mlp/Q_all6_eval.csv'
        if tag.startswith('R'):return p/'combinations_v5_baseline_control/R_paired_runs.csv'
        if tag in TAG_TO_LOSS:return p/'combinations_v5_losses'/f'{tag}_{TAG_TO_LOSS[tag]}_all6_eval.csv'
        raise KeyError(tag)

    def _verify(self,tag):
        f=self._table_path(tag);require(f.is_file(),f'Missing {tag}: {f}')
        df=pd.read_csv(f);require(set(zip(df.encoder,df.feature))==EXPECTED,f'{tag}: not all six conditions')
        if tag in ('O','P','AC'):
            keys=df[['encoder','feature','speakers','subset_seed']].drop_duplicates()
            require(len(keys)==54 and set(keys.speakers)=={10,20,40} and set(keys.subset_seed)=={1234,2027,3407},f'{tag}: not all 54 runs')
            require(not df.duplicated(['encoder','feature','speakers','subset_seed','method']).any(),f'{tag}: duplicate runs')
            require((df.groupby('method').size()==54).all(),f'{tag}: incomplete method rows')
        elif tag.startswith('R'):
            req=60 if tag=='Rall' else 6
            d=df if tag=='Rall' else df[df.speakers==119]
            require(len(d)==req*4 and not d.duplicated(['encoder','feature','speakers','subset_seed','comparison']).any(),f'{tag}: incomplete controls')
        else:
            require(not df.duplicated(['encoder','feature','method']).any(),f'{tag}: duplicate methods')
            require((df.groupby('method').size()==6).all(),f'{tag}: incomplete method rows')
        if tag=='I':
            require(set(df.method)=={'LDA','PLDA','LDA_Adapter_50_50','LDA_then_PLDA'},'I: missing sequential method or comparison rows')
            for enc,feat,slug in base.CONDITIONS:
                stem=self.out/'combinations_v2'/f'I_LDA_then_PLDA_{slug}_{feat}'
                require(stem.with_name(stem.name+'_selected.json').is_file(),f'I: missing selected settings for {slug}/{feat}')
                require(stem.with_name(stem.name+'_scores.npz').is_file(),f'I: missing scores for {slug}/{feat}')
        return df

    def execute(self,tag):
        if tag in self.done:return self._verify(tag)
        for dep in DEPS.get(tag,()):self.execute(dep)
        print('\n===',tag,'===',flush=True)
        # Re-run the original per-condition resume checks, rather than trusting
        # a summary CSV or copying incomplete archived results into the run.
        if tag=='backend':backend.fit_all(self.root,self.out)
        elif tag=='A':self.combo.fusion()
        elif tag=='G':self.nxt.lda_plda_fusion()
        elif tag=='H':self.nxt.plda_adapter_fusion()
        elif tag=='I':self.nxt.lda_plda_all6()
        elif tag=='M':self.complete.lda_adapter_standardized()
        elif tag=='N':self.complete.triple_fusion()
        elif tag=='O':self.complete.few_classical()
        elif tag=='P':self.complete.few_adapter()
        elif tag=='AC':self.final.few('Triplet')
        elif tag=='R119':
            # Never replace an already complete full control with only its 119-speaker slice.
            try:self._verify('Rall')
            except (RuntimeError,FileNotFoundError):run_R(self.nxt,False)
        elif tag=='Rall':run_R(self.nxt,True)
        elif tag=='K':self.nxt.glu(False)
        elif tag=='L':self.nxt.glu(True)
        elif tag=='Q':run_plain_mlp_Q(self.nxt)
        elif tag=='AF':self.final.four_way()
        elif tag=='AG':self.final.nplda_triplet()
        elif tag in TAG_TO_LOSS:self.losses.run(TAG_TO_LOSS[tag])
        else:raise KeyError(tag)
        result=self._verify(tag)
        (self.markers/f'{tag}.json').write_text(json.dumps({'stage':tag,'rows':len(result),'table':str(self._table_path(tag))},indent=2))
        self.done.add(tag);return result

    def run_sequential(self):
        """Run only LDA -> PLDA for the six systems, with its original prerequisites."""
        return self.execute('I').query("method == 'LDA_then_PLDA'").reset_index(drop=True)

    def run(self,numbers=(1,2,3,4,5,6,7)):
        if isinstance(numbers,int):numbers=(numbers,)
        for num in numbers:
            require(num in EXPERIMENTS,f'Unknown paper experiment {num}')
            print(f'\n######## Paper Experiment {num} ########',flush=True)
            for tag in EXPERIMENTS[num]:self.execute(tag)
            (self.markers/f'experiment_{num}.json').write_text(json.dumps({'experiment':num,'stages':EXPERIMENTS[num]},indent=2))
        return self.out

    def export(self,include_models=False):
        # Separate from the included reference archive; no claim that all
        # experiments are complete unless the corresponding checks passed.
        import paper_tables
        paper_tables.build(self.out,self.out/'paper_tables',strict=False)
        target=self.out/'paper_results.zip'
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.out.rglob('*')):
                if f.is_file() and (f.suffix in ('.csv','.json') or (include_models and f.suffix in ('.npz','.pt'))):z.write(f,f.relative_to(self.out))
        return target


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--out');p.add_argument('--device');p.add_argument('--experiments',nargs='+',type=int,default=list(EXPERIMENTS));p.add_argument('--inventory-only',action='store_true');p.add_argument('--include-models',action='store_true');a=p.parse_args()
    runner=PaperExperiments(a.root,a.out,a.device);print(runner.inventory().to_string(index=False))
    if not a.inventory_only:runner.run(a.experiments);print(runner.export(a.include_models))

if __name__=='__main__':main()
