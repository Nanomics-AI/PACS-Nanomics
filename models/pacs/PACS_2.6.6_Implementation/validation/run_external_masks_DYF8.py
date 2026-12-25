"""External-mask smoke benchmark on the actual DYF8 input, both full solvers."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'pacs_app/tools'))
from validate_deployment import *
lab=sys.argv[1];seed=90210+['random','low','sample-block'].index(lab)
full=ROOT/'validation/DYF8_actual_comparison/provided_input';y=read_matrix(full/'implementation/Prepared_Inputs/protein.csv');m=read_meta(full/'implementation/Prepared_Inputs/metadata.csv');ma=external_mask(y,m,lab,seed);assert ma.any()
d=ROOT/'validation/external_DYF8'/lab;d.mkdir(parents=True,exist_ok=False);clone_input(ROOT/'validation/input_DYF8',d/'input',mask=y.mask(ma));pd.DataFrame(ma,index=y.index,columns=y.columns).to_csv(d/'mask.csv')
digest=hashlib.sha256(np.packbits(ma).tobytes()).hexdigest();st=m.role.eq('study').to_numpy();test=ma[st];true=y.to_numpy()[st];r=[]
for name,cli in [('v20',ROOT/'baselines/PACS_2.0/run_pacs.py'),('implementation',ROOT/'pacs_app/run_pacs.py')]:
 run_cli(cli,d/'input',d/name,'joint-imputation','guarded',d/f'{name}.log');a=read_matrix(d/name/'primary/study_imputed.csv');t=read_matrix(d/name/'primary/technical_offsets.csv');same_axes(y,t);same_axes(y.loc[st],a);pred=a.to_numpy()+t.to_numpy()[st];n=int(test.sum());valid=test&np.isfinite(pred);cnt=int(valid.sum());r.append(dict(seed=seed,mask=lab,model=name,mask_sha256=digest,n_masked=n,n_predicted=cnt,coverage=cnt/n,rmse_raw_log2=float(np.sqrt(np.mean((pred[test]-true[test])**2))) if n==cnt else None));pd.DataFrame(r).to_csv(d/'summary.csv',index=False)
print(r)
