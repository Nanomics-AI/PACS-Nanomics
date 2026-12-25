"""Same mask fixed-rank comparison of legacy ModuleGMF and unified GMF on DYF8.
Legacy offsets derived solely from QC; no study holdout target used to learn them.
This is not the full legacy nested candidate selection.
"""
import os,sys,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT)]
import numpy as np,pandas as pd
from unified_gmf import read_inputs,make_design,UnifiedGMF,block_mask
from joint_gmf import ModuleGMF
from calibration import mask_values
from sparse_validation import repair_mask
p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--legacy-offsets',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();c,y,h,m,Z,_=read_inputs(a.input);Y=y.to_numpy();nat=~np.isfinite(Y);B,X,ix,gs,anchored,_,_=make_design(m,h,c);st=m.role.eq('study').to_numpy();T=pd.read_csv(a.legacy_offsets,index_col=0).loc[y.index,y.columns].to_numpy()[st];rows=[]
for lab,ma in [(lab,repair_mask(Y,mask_values(Y,193+i,i==1),min_train=2)&st[:,None]) for i,lab in enumerate(('random','low'))]+[('sample-block',block_mask(Y,gs,195)&st[:,None])]:
 A=Y.copy();A[ma]=np.nan;M=ma[st];g=ModuleGMF(2,8,False,False,1000).fit(A[st],T,nat[st],Z,np.full(Y.shape[1],.45),None);pred=g.predict(T,nat[st])+T
 new=UnifiedGMF(2).fit(A,B,X,ix,gs,anchored,Z,nat);pnew=new.predict(nat)[st];
 for name,gg,prediction in [('Legacy ModuleGMF rank2',g,pred),('Unified GMF rank2',new,pnew)]:
  err=prediction[M]-Y[st][M];rows.append(dict(mask=lab,model=name,rank=2,converged=gg.converged,matched_cells=int(M.sum()),rmse=float(np.sqrt(np.mean(err*err))),mae=float(np.mean(np.abs(err)))))
pd.DataFrame(rows).to_csv(a.output,index=False);print(pd.DataFrame(rows).to_string(index=False))
