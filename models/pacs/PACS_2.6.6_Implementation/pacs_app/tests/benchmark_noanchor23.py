import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
from covariate_gmf import CovariateGMF,design
from calibration import mask_values
from sparse_validation import repair_mask

def fixture(out,case,seed=83):
    rng=np.random.default_rng(seed);n=72;p=120;plate=np.tile(['P1','P2','P3'],24);bio=np.repeat(['HC','S'],36);group=(bio=='S').astype(float);material=[f'M{i}' for i in range(n)]
    if case=='confounded':plate=np.where(group,'P2','P1')
    if case=='repeated':material=[f'M{i//3}' for i in range(n)]
    v=rng.normal(0,.45,(3,p));u=rng.normal(size=(n,3));
    if case=='repeated':u=np.repeat(u[::3],3,axis=0)
    effect=np.r_[np.zeros(p//3),rng.normal(.65,.15,p-p//3)];truth=15+rng.normal(0,1.4,p)+group[:,None]*effect+u@v
    b=rng.normal(0,.38,(3,p));b[:,:p//3]=0;b-=b.mean(0);off=b[np.array([int(x[1])-1 for x in plate])];off-=off.mean(0)
    if case in ('null','confounded'):off*=0
    measured=truth+off+rng.normal(0,.12,(n,p));mask=rng.random((n,p))<.14;obs=measured.copy();obs[mask]=np.nan
    m=pd.DataFrame(dict(run_id=[f'R{i}' for i in range(n)],material_id=material,plate=plate,biological_group=bio)).set_index('run_id');cols=[f'P{i}' for i in range(p)];d=out/case;d.mkdir(parents=True,exist_ok=True)
    for name,x in [('protein',obs),('truth',truth),('technical_truth',off)]:pd.DataFrame(x,index=m.index,columns=cols).to_csv(d/(name+'.csv'))
    m.to_csv(d/'metadata.csv');(d/'input_settings.json').write_text(json.dumps(dict(protein_file='protein.csv',help_file=None,metadata_file='metadata.csv',protein_scale='log2',protein_orientation='run-by-protein',technical_covariates=['plate'],biological_covariates=['biological_group'],seed=183),indent=2))
    return obs,truth,off,m

def score(y,truth,off,m,est):
    ok=np.isfinite(y);a=y-est;g=m.biological_group.eq('S').to_numpy();fc=lambda x:np.nanmean(x[g],0)-np.nanmean(x[~g],0);tr=truth.copy();tr[~ok]=np.nan
    return dict(abundance_RMSE=float(np.sqrt(np.mean((a[ok]-truth[ok])**2))),technical_RMSE=float(np.sqrt(np.mean((est[ok]-off[ok])**2))),biological_FC_RMSE=float(np.sqrt(np.mean((fc(a)-fc(tr))**2))),offtarget_RMS=float(np.sqrt(np.mean(est[:,:40]**2))))
if __name__=='__main__':
    out=ROOT/'QA_2_3'/'fixtures';rows=[]
    for case in ('balanced','confounded','null','repeated'):
        y,tr,off,m=fixture(out,case);B,T,a=design(m,['plate'],['biological_group']);
        for name,r in [('Raw',None),('Covariate-only',0),('Joint-GMF-rank4',4)]:
            if r is None:est=np.zeros_like(y);status=True
            else:g=CovariateGMF(r).fit(y,B,T);est=g.offset;status=g.converged
            rows.append(dict(case=case,model=name,technical_identified=a['technical_identified'],converged=status,**score(y,tr,off,m,est)))
    pd.DataFrame(rows).to_csv(ROOT/'QA_2_3'/'truth_metrics.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
