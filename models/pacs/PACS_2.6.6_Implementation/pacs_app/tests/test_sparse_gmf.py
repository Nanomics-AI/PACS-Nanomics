"""Synthetic regression only; NOT DYF data."""
from pathlib import Path
import sys,os,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
import numpy as np,pandas as pd
from calibration import mask_values,rmse
from sparse_validation import repair_mask,mask_diagnostics
from joint_gmf import ModuleGMF
rng=np.random.default_rng(14);n=69;p=240;h=12
plates=np.repeat(['P1','P2','P3'],[23,23,23]);qc=np.zeros(n,bool);qc[[*range(5),*range(23,28),*range(46,51)]]=True
U=rng.normal(size=(n,3));U[qc]=0;v=rng.normal(0,.45,(3,p));mu=rng.uniform(17,26,p);technical=rng.normal(0,.35,n)+np.repeat([-.3,0,.3],23)
y=mu+U@v+technical[:,None]+rng.normal(0,.25,(n,p));miss=rng.random(y.shape)<.55;miss[:,0:25]=False;y[miss]=np.nan
si=np.flatnonzero(~qc)
for j in range(160,230):
    y[si,j]=np.nan;ix=rng.choice(si,2 if j<220 else 1,replace=False);y[ix,j]=mu[j]+technical[ix]+rng.normal(0,.3,len(ix))
y[si,230:]=np.nan
H=23+technical[:,None]+rng.normal(0,.08,(n,h));ids=[f'RUN{i:03}' for i in range(n)];cols=[f'P{i:04}' for i in range(p)]
d=ROOT/'tests'/'sparse_fixture';d.mkdir(exist_ok=True)
pd.DataFrame(y,index=ids,columns=cols).T.to_csv(d/'protein.csv',index_label='protein_id');pd.DataFrame(H,index=ids,columns=[f'H{i:02}' for i in range(h)]).T.to_csv(d/'help.csv',index_label='help_id');pd.DataFrame({'run_id':ids,'role':np.where(qc,'qc','study'),'material_id':np.where(qc,'POOL',ids),'plate':plates,'biological_group':np.where(qc,'',np.where(np.arange(n)%2,'A','B'))}).to_csv(d/'metadata.csv',index=False)
(d/'input_settings.json').write_text(json.dumps(dict(protein_scale='log2',help_scale='log2',help_spike_mode='fixed',detection_mode='mar',seed=183)))
Y=y[~qc];rows=[];bad=[]
for seed in range(100):
    union=mask_values(Y,seed,False)|mask_values(Y,seed+1,True);before=mask_diagnostics(Y,union);after=mask_diagnostics(Y,repair_mask(Y,union,2));assert after['unsupported_holdouts']==0
    if before['unsupported_holdouts']:bad.append(seed)
    rows.append(dict(seed=seed,old_unsupported=before['unsupported_holdouts'],fixed_unsupported=after['unsupported_holdouts']))
assert bad
pd.DataFrame(rows).to_csv(ROOT/'tests'/'mask_regression.csv',index=False)
seed=bad[0];mask=mask_values(Y,seed,False)|mask_values(Y,seed+1,True);A=Y.copy();A[mask]=np.nan;nat=~np.isfinite(Y);t=np.zeros_like(Y);Z=np.zeros((p,0));g=ModuleGMF(2,8,False,False,500).fit(A,t,nat,Z,np.full(p,.45),None);pred=g.predict(t,nat);old=mask_diagnostics(Y,mask,pred);assert np.isnan(rmse(pred,Y,mask));print('OLD UNION REPRODUCED',seed,old,flush=True)
fixed=repair_mask(Y,mask,2);A=Y.copy();A[fixed]=np.nan;g=ModuleGMF(2,8,False,False,500).fit(A,t,nat,Z,np.full(p,.45),None);new=mask_diagnostics(Y,fixed,g.predict(t,nat));assert new['prediction_coverage']==1 and np.isfinite(new['rmse']);print('FIXED',new,flush=True)
(ROOT/'tests'/'sparse_regression_summary.json').write_text(json.dumps(dict(study=54,qc=15,proteins=p,observed=int(np.isfinite(Y).sum()),missing_pct=float(100*nat.mean()),old_failure_seeds=len(bad),seeds_tested=100,old={**old,'rmse':None},fixed=new),indent=2))
