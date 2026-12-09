"""Regenerate paper tables from actual CSVs (never from rounded TeX values)."""
from pathlib import Path
import argparse,json
import pandas as pd
from bao_sitw_next import EPOCHS
from bao_sitw_combinations import CONDITIONS
from bao_sitw_losses import TAGS

ORDER=[(enc,feat) for enc,feat,slug in CONDITIONS]
KEY=['encoder','feature']
MET=['eer_pct','minDCF']
D1='combinations_v1';D2='combinations_v2';D3='combinations_v3';D4='combinations_v4_plain_mlp';D5='combinations_v5_losses';DR='combinations_v5_baseline_control';D6='combinations_v6_final'


def build(root,dest,strict=True):
    root=Path(root);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True); cache={};status=[]
    backend='backend/' if (root/'backend').is_dir() else ''
    def read(f):
        if f not in cache:cache[f]=pd.read_csv(root/f)
        return cache[f]
    def sel(f,method,**where):
        d=read(f);d=d[d.method==method]
        for k,v in where.items():d=d[d[k]==v]
        if set(zip(d.encoder,d.feature))!=set(ORDER) or len(d)!=6:raise ValueError(f'Expected six rows: {f} {method}')
        return d[KEY+MET].assign(source=f,source_method=method)
    def loss(obj,m):return sel(f'{D5}/{TAGS[obj]}_{obj}_all6_eval.csv',m)
    def controls(name):
        f=f'{DR}/R_paired_runs.csv';d=read(f);d=d[(d.speakers==119)&(d.comparison==name)]
        if len(d)!=6 or set(zip(d.encoder,d.feature))!=set(ORDER):raise ValueError('Incomplete controls')
        return d.rename(columns={'baseline_fusion_eer':'eer_pct','baseline_fusion_minDCF':'minDCF'})[KEY+MET].assign(source=f,source_method=name)
    def stack(rows):return pd.concat([df.assign(method=key) for key,df in rows],ignore_index=True)
    def main1():return stack([(label,sel(backend+'all6_backend_eval.csv',key)) for label,key in [('Unadapted','baseline'),('LDA','LDA'),('PLDA','PLDA'),('SupCon','adapter')]]+[('Triplet',loss('Triplet','Triplet'))])
    def main2(include_sequential=True):return stack([
        ('LDA + Unadapted',controls('LDA_raw50'))]+([
        ('LDA -> PLDA',sel(f'{D2}/I_LDA_then_PLDA_all6_eval.csv','LDA_then_PLDA'))] if include_sequential else [])+[
        ('LDA + PLDA',sel(f'{D2}/G_LDA_PLDA_fusion_all6_eval.csv','LDA_PLDA_z50')),
        ('LDA + SupCon',sel(f'{D1}/A_all6_eval.csv','LDA_Adapter_50_50')),
        ('LDA + Triplet',loss('Triplet','LDA+Triplet_direct')),
        ('LDA + PLDA + Unadapted',controls('LDA_PLDA_z_equal')),
        ('LDA + PLDA + SupCon',sel(f'{D3}/N_triple_fusion_all6_eval.csv','LDA_Adapter_PLDA_z_equal')),
        ('LDA + PLDA + Triplet',loss('Triplet','LDA+PLDA+Triplet_z_equal'))])
    def wide(d,metric):
        p=d.pivot(index='method',columns=KEY,values=metric).reindex(index=d.method.drop_duplicates(),columns=pd.MultiIndex.from_tuples(ORDER))
        p.columns=[f'{x}/{y}' for x,y in p.columns];p['Mean']=p.mean(axis=1);return p.reset_index()
    def full_tables(d,stem):
        d.to_csv(dest/f'{stem}_runs.csv',index=False)
        w=wide(d,'eer_pct');w=w.rename(columns={'Mean':'Mean EER'});w['Mean MinDCF']=wide(d,'minDCF')['Mean'];w.to_csv(dest/f'{stem}_eer.csv',index=False)
        wide(d,'minDCF').to_csv(dest/f'{stem}_mindcf.csv',index=False)
    def few():
        O=f'{D3}/O_few_classical_runs.csv';P=f'{D3}/P_few_adapter_runs.csv';AC=f'{D6}/AC_runs.csv'
        rows=[]
        for f,method,label in [(O,'baseline','Unadapted'),(O,'LDA','LDA'),(O,'PLDA','PLDA'),(P,'Adapter_early','SupCon'),(AC,'Adapter_common_early','Triplet'),(O,'LDA_PLDA_z50','LDA + PLDA'),(P,'LDA_Adapter_raw50_common_early','LDA + SupCon'),(AC,'LDA_Adapter_raw50_common_early','LDA + Triplet'),(P,'LDA_Adapter_PLDA_z_equal_common_early','LDA + PLDA + SupCon'),(AC,'LDA_Adapter_PLDA_z_equal_common_early','LDA + PLDA + Triplet')]:
            d=read(f);d=d[d.method==method].copy();keys=KEY+['speakers','subset_seed'];expected={(enc,feat,n,s) for enc,feat in ORDER for n in (10,20,40) for s in (1234,2027,3407)}
            if len(d)!=54 or set(d[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete few-speaker data '+f+' '+method)
            rows.append(d[keys+MET].assign(method=label,source=f,source_method=method))
        d=pd.concat(rows,ignore_index=True);d.to_csv(dest/'experiment_03_runs.csv',index=False)
        all119=pd.concat([main1(),main2(include_sequential=False)]);all119=all119[all119.method.isin(d.method.unique())]
        a=d.groupby(['method','speakers'])[MET].mean().reset_index();b=all119.groupby('method')[MET].mean().reset_index().assign(speakers=119);a=pd.concat([a,b]);
        for met in MET:a.pivot(index='method',columns='speakers',values=met).reindex(d.method.drop_duplicates()).to_csv(dest/f'experiment_03_{met}.csv')
        disp=d.groupby(['method','speakers']+KEY)[MET].std().groupby(['method','speakers']).mean().reset_index();disp=disp[disp.method!='Unadapted'];disp.to_csv(dest/'appendix_E_dispersion.csv',index=False)
        for name in ('LDA + SupCon','LDA + Triplet'):
            x=d[d.method=='LDA'].set_index(keys);y=d[d.method==name].set_index(keys).reindex(x.index);print(name,'EER wins',int((y.eer_pct<x.eer_pct).sum()),'/54; MinDCF wins',int((y.minDCF<x.minDCF).sum()),'/54')
    def arch():
        f=f'{D4}/Q_architecture_comparison.csv';d=read(f);q=d.groupby(['architecture','combination']);
        if len(d)!=96 or not (q.size()==6).all():raise ValueError('Incomplete architecture results')
        d.to_csv(dest/'experiment_04_runs.csv',index=False);q[MET].mean().reset_index().to_csv(dest/'experiment_04_mean.csv',index=False)
    def objectives():
        rows=[]
        for obj in ('CE','AMSoftmax','AAMSoftmax','AlternatingCE','SupCon','Triplet','GE2E','AngularProto','LogisticAL','original_SupCon'):
            for combo,key in [('alone',obj),('with_LDA',f'LDA+{obj}_direct'),('with_LDA_PLDA',f'LDA+PLDA+{obj}_z_equal')]:
                rows.append(loss('Triplet' if obj=='original_SupCon' else obj,key).assign(objective=obj,combination=combo))
        d=pd.concat(rows);d.to_csv(dest/'experiment_05_runs.csv',index=False);d.groupby(['objective','combination'])[MET].mean().reset_index().to_csv(dest/'experiment_05_mean.csv',index=False)
    def extra():
        d=stack([('Z-score',sel(backend+'all6_backend_eval.csv','zscore')),('Z-score + SupCon (direct average)',sel(backend+'all6_backend_eval.csv','fusion')),
           ('LDA + SupCon (standardized)',sel(f'{D3}/M_LDA_Adapter_standardized_all6_eval.csv','LDA_Adapter_z50')),('LDA + Triplet (standardized)',loss('Triplet','LDA+Triplet_z50')),
           ('PLDA + SupCon',sel(f'{D2}/H_PLDA_Adapter_fusion_all6_eval.csv','PLDA_Adapter_z50')),('PLDA + Triplet',loss('Triplet','PLDA+Triplet_z50')),
           ('LDA + PLDA (selected weights)',sel(f'{D2}/G_LDA_PLDA_fusion_all6_eval.csv','LDA_PLDA_dev_weight')),('LDA + SupCon (selected weights)',sel(f'{D3}/M_LDA_Adapter_standardized_all6_eval.csv','LDA_Adapter_dev_weight')),
           ('LDA + PLDA + SupCon (selected weights)',sel(f'{D3}/N_triple_fusion_all6_eval.csv','LDA_Adapter_PLDA_dev_weight')),('LDA + PLDA + SupCon + Triplet',sel(f'{D6}/AF_all6_eval.csv','LDA+PLDA+original_SupCon+Triplet_z_equal'))]);d.to_csv(dest/'experiment_06_runs.csv',index=False);d.groupby('method',sort=False)[MET].mean().reset_index().to_csv(dest/'experiment_06_mean.csv',index=False)
    def nplda():
        d=stack([('NPLDA (EER)',loss('NPLDA','NPLDA')),('NPLDA (MinDCF)',loss('NPLDA','NPLDA_DCF_selected')),('LDA + NPLDA (MinDCF)',loss('NPLDA','LDA+NPLDA_DCF_selected_z50')),('LDA + NPLDA (MinDCF) + SupCon',loss('NPLDA','LDA+NPLDA_DCF_selected+original_SupCon_z_equal')),('LDA + NPLDA (MinDCF) + Triplet',sel(f'{D6}/AG_all6_eval.csv','LDA+NPLDA_DCF_selected+Triplet_z_equal'))]);d.to_csv(dest/'experiment_07_runs.csv',index=False);d.groupby('method',sort=False)[MET].mean().reset_index().to_csv(dest/'experiment_07_mean.csv',index=False)
    def settings():
        rows=[]
        for enc,feat,slug in CONDITIONS:
            s='backend_selected.json' if (slug,feat)==('ecapa','fbank') else f'{slug}_{feat}_backend_selected.json';d=json.loads((root/(backend+s)).read_text());aa=json.loads((root/f'{D5}/AA_SupCon_{slug}_{feat}_selected.json').read_text())['SupCon'];v=json.loads((root/f'{D5}/V_Triplet_{slug}_{feat}_selected.json').read_text())['Triplet'];rows.append(dict(encoder=enc,feature=feat,lda_reg=d['LDA']['reg'],plda_dim=d['PLDA']['dim'],plda_reg=d['PLDA']['reg'],supcon_epochs=EPOCHS[slug,feat],supcon_retrained_epochs=aa['epoch'],triplet_margin=v['config']['margin'],triplet_epochs=v['epoch']))
        pd.DataFrame(rows).to_csv(dest/'appendix_A_selected.csv',index=False)
    def experiment2():
        d=main2()
        rows=[]
        for enc,feat,slug in CONDITIONS:
            j=json.loads((root/f'{D2}/I_LDA_then_PLDA_{slug}_{feat}_selected.json').read_text())
            best=j.get('original',j)  # ECAPA/FBank may reuse the original D pilot
            rows.append(dict(encoder=enc,feature=feat,plda_dim=int(best['dim']),plda_reg=float(best['reg']),dev_eer_pct=float(best['dev_eer_pct'])))
        full_tables(d,'experiment_02')
        pd.DataFrame(rows).to_csv(dest/'experiment_02_sequential_selected.csv',index=False)
    def control_summary():
        d=read(f'{DR}/R_paired_runs.csv');d.groupby(['comparison','speakers']).agg(runs=('eer_win','size'),eer_wins=('eer_win','sum'),mindcf_wins=('minDCF_win','sum'),baseline_eer=('baseline_fusion_eer','mean'),adapter_eer=('adapter_fusion_eer','mean')).reset_index().to_csv(dest/'control_summary.csv',index=False)
    jobs={'1':lambda:full_tables(main1(),'experiment_01'),'2':experiment2,'3':few,'4':arch,'5':objectives,'6':extra,'7':nplda,'A':settings,'control':control_summary}
    for key,fn in jobs.items():
        try:fn();status.append(dict(table=key,status='complete',error=''))
        except (FileNotFoundError,ValueError,KeyError) as e:status.append(dict(table=key,status='unavailable',error=str(e)));print('Table',key,'unavailable:',e)
    d=pd.DataFrame(status);d.to_csv(dest/'table_status.csv',index=False)
    if strict and (d.status!='complete').any():raise RuntimeError(d.to_string(index=False))
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--dest',required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();print(build(a.root,a.dest,not a.allow_partial).to_string(index=False))
