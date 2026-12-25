from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'pacs_app'),str(ROOT/'pacs_app/core'),str(ROOT/'pacs_app/tests')]
from run_pacs import prepare_inputs
from routine import fit_response
from study_transfer import transfer
from test_study_transfer import fixture
out=ROOT/'validation/pooled_component';out.mkdir(exist_ok=True)
rows=[]
for ds in ['input_DYF8','input_DYF48_quantized','synthetic_transfer','synthetic_null']:
 if ds.startswith('input'):
  y,h,m,*_=prepare_inputs(ROOT/'validation'/ds,out/ds/'prepared','routine-qc','joint-normalization');B=T=None
 else:y,h,m,B,T=fixture(kind=ds.split('_')[1])
 qc=m.role.eq('calibration').to_numpy();st=m.role.eq('study').to_numpy();base,_=fit_response(y,h,m,qc,'HELP + plate')
 for pooled in [False,True]:
  o,a=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,out/ds/('pooled' if pooled else 'legacy'),pooled=pooled);r={'data':ds,'pooled':pooled,'accepted':a['accepted'],'selected':a.get('selected'),'outer_vs_fixed':(a.get('outer_score') or {}).get('cross_ratio'),'outer_vs_raw':(a.get('outer_vs_raw') or {}).get('cross_ratio'),'reason':a.get('reason'),'qc_unchanged':bool(np.array_equal(o[qc],base[qc]))}
  if B is not None:
   v=y.to_numpy();ok=np.isfinite(v)&st[:,None];bio=np.broadcast_to(np.arange(v.shape[1])<v.shape[1]//3,v.shape);r.update(truth_rmse=np.sqrt(np.mean((v-o-B)[ok]**2)),technical_rmse=np.sqrt(np.mean((o-T)[ok]**2)),off_target=np.sqrt(np.mean(o[ok&bio]**2)))
  rows.append(r);print(r,flush=True)
pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
