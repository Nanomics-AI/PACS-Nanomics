"""Same legacy synthetic inputs, fixed rank, compare old/new truth metrics."""
import os,sys,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT),str(ROOT/'tests')]
import numpy as np,pandas as pd
from unified_gmf import read_inputs,make_design,UnifiedGMF
from benchmark_noanchor23 import score
from covariate_gmf import design,CovariateGMF
p=argparse.ArgumentParser();p.add_argument('--inputs',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();rows=[]
for case in ('balanced','confounded','null','repeated'):
 d=a.inputs/case;c,y,h,m,Z,_=read_inputs(d,True);Y=y.to_numpy();truth=pd.read_csv(d/'truth.csv',index_col=0).loc[y.index,y.columns].to_numpy();off=pd.read_csv(d/'technical_truth.csv',index_col=0).loc[y.index,y.columns].to_numpy();B,X,ix,gs,an,au,_=make_design(m,h,c);g=UnifiedGMF(4).fit(Y,B,X,ix,gs,an,Z,~np.isfinite(Y));B0,T0,_=design(m,['plate'],['biological_group']);old=CovariateGMF(4).fit(Y,B0,T0)
 for name,est,con in [('Raw',np.zeros_like(Y),True),('2.3 CovariateGMF rank4',old.offset,old.converged),('2.5 Unified rank4',g.offset,g.converged)]:rows.append(dict(case=case,model=name,converged=con,**score(Y,truth,off,m,est)))
 print(case,flush=True)
pd.DataFrame(rows).to_csv(a.output,index=False)
