import sys,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from routine import fit_response
from shared_response_prior import benchmark
p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(a.prepared/n,index_col=0)
y=read('protein.csv');h=read('help-intensity.csv');m=read('metadata.csv');m['plate']=m.plate.astype(str)
# Prepared inputs are run x feature, in log2. Fail rather than silently align wrong data.
assert y.index.equals(m.index) and h.index.equals(m.index),(y.shape,h.shape,m.shape)
b=pd.read_csv(a.baseline,index_col=0).loc[y.index,y.columns].to_numpy();q=m.role.eq('calibration').to_numpy()
au,r,_=benchmark(y,h,m,q,b,fit_response);(a.output/'audit.json').write_text(json.dumps(au,indent=2,allow_nan=False));pd.DataFrame(r).to_csv(a.output/'rows.csv',index=False)
if r:
 d=pd.DataFrame(r);s=d[d.scope.eq('cross')].groupby('model').agg(mean_sample_RMSE=('rmse','mean'),pair_cells=('n','sum'));s.to_csv(a.output/'summary.csv');print(s.to_string())
print(json.dumps(au,indent=2))
