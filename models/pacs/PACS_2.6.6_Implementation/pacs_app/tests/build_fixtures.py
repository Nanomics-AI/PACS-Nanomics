"""Build format-converted software test inputs from historical SYNTHETIC fixtures only."""
from pathlib import Path
import pandas as pd,numpy as np,json
ROOT=Path(__file__).resolve().parent; F=ROOT/'fixtures'; OUT=ROOT/'converted'
def make(name,full=False):
    d=OUT/name;d.mkdir(parents=True,exist_ok=True)
    read=lambda n:pd.read_csv(F/f'synthetic_{n}.csv',index_col=0,dtype={0:str,'material_id':str,'plate':str})
    m=read('metadata');y=read('protein');h=read('HELP')
    if full:
        for r,ids in [('target_adapt',range(20,26)),('target_validation',range(26,32)),('joint_gate',range(32,38)),('variance',range(8,20))]:m.loc[m.material_id.isin(map(str,ids)) & m.role.eq('unused'),'role']=r
        ix=m.index; y.loc[ix].T.to_csv(d/'protein.csv',index_label='protein_id');h.loc[ix].T.to_csv(d/'help.csv',index_label='help_id');m.to_csv(d/'metadata.csv',index_label='run_id')
        read('feature_covariates').to_csv(d/'feature_covariates.csv',index_label='protein_id');read('modules').to_csv(d/'modules.csv',index_label='protein_id')
        c=dict(protein_scale='log2',help_scale='log2',help_spike_mode='variable',feature_file='feature_covariates.csv',modules_file='modules.csv',detection_mode='mar',seed=12007)
    else:
        ix=m.index[m.role.eq('study')|(m.role.eq('calibration') & m.material_id.eq('0'))];m=m.loc[ix].copy();y=y.loc[ix];h=h.loc[ix];ids=[f'{i+1:04d}' for i in range(len(ix))];m.index=y.index=h.index=ids
        # Format-test only: remove known simulated spike variation, never do this to actual study data.
        h=h.sub(m.spike_log2,axis=0);m=m.drop(columns='spike_log2');m.loc[m.role.eq('calibration'),'role']='qc';m.loc[m.role.eq('qc'),'material_id']='QC_POOL_01';
        y.columns=[f'{i+1:04d}' for i in range(y.shape[1])];np.exp2(y).T.to_csv(d/'protein.csv',index_label='protein_id');np.exp2(h).T.to_csv(d/'help.csv',index_label='help_id');m.to_csv(d/'metadata.csv',index_label='run_id');c=dict(protein_scale='linear',help_scale='linear',help_spike_mode='fixed',detection_mode='mar')
    (d/'input_settings.json').write_text(json.dumps(c,indent=2))
make('routine',False);make('full',True)
