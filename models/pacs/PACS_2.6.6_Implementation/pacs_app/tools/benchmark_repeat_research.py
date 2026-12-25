"""Read a completed Anchored run and compare candidate technical repeat policies.
No new correction is applied; source outputs are never modified.
"""
import argparse,sys,json
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from lopo_repeat import run_candidate
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists() and any(a.output.iterdir()):p.error('Research output must be empty')
if a.output.resolve()==a.results.resolve() or a.results.resolve() in a.output.resolve().parents:p.error('Choose separate research output directory')
y=pd.read_csv(a.results/'Prepared_Inputs/protein.csv',index_col=0);m=pd.read_csv(a.results/'Prepared_Inputs/metadata.csv',index_col=0,dtype={'plate':str});m=m.loc[y.index]
base=pd.read_csv(a.results/'primary/fixed_T0_offsets.csv',index_col=0).loc[y.index,y.columns].to_numpy();prior=pd.read_csv(a.results/'primary/technical_offsets.csv',index_col=0).loc[y.index,y.columns].to_numpy()
_,audit=run_candidate(y,m,base,prior,a.output)
print(json.dumps(audit,indent=2,ensure_ascii=False))
