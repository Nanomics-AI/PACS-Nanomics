"""Quick repeat-only technical benchmark; no GMF, no scientific approval.
Use existing prepared PACS input directory and optionally fixed T0 offsets.
Raw-only mode independently checks same-material latent factors on all proteins.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'core'))
from run_pacs import prepare_inputs
from routine import fit_response
from study_transfer import transfer
from repeat_latent import repeat_latent
from study_material_diagnostics import write
from io_safe import read_indexed

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--baseline-offsets',type=Path);ap.add_argument('--raw-only',action='store_true');ap.add_argument('--self-test-fixture',action='store_true');a=ap.parse_args();out=a.output.resolve();source=a.input.resolve()
    if out==source or out in source.parents or source in out.parents:raise ValueError('Output must be separate from input')
    out.mkdir(parents=True,exist_ok=False);y,h,m,c,_,info=prepare_inputs(source,out/'Prepared_Inputs','routine-qc','normalization-only',a.self_test_fixture);qc=m.role.eq('calibration');eligible=h.loc[qc].notna().mean(0)>=.8;qc=qc&(h.loc[:,eligible].notna().mean(1)>=.8)&y.notna().any(axis=1);st=m.role.eq('study');seed=c['seed']
    if a.raw_only and a.baseline_offsets:raise ValueError('Choose --raw-only OR --baseline-offsets')
    if a.raw_only:base=np.zeros(y.shape);prior=base.copy();ta={'attempted':False,'accepted':False,'reason':'Raw-only benchmark'}
    else:
        if a.baseline_offsets:
            t=read_indexed(a.baseline_offsets);assert set(t.index)==set(y.index) and set(t.columns)==set(y.columns),'Offset IDs differ from input';base=t.loc[y.index,y.columns].to_numpy(float)
            if not np.isfinite(base).all():raise ValueError('Nonfinite baseline offsets')
        else:base,_=fit_response(y,h,m,qc,'HELP + plate')
        prior,ta=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,seed,out)
    offsets,la=repeat_latent(y,m,base,prior,ta,out,seed);t=pd.DataFrame(offsets,index=y.index,columns=y.columns);t.to_csv(out/'technical_offsets.csv');(y-t).to_csv(out/'normalized_observed.csv');summary=write(y,m,{'Raw':t*0,'Fixed T0':pd.DataFrame(base,index=y.index,columns=y.columns),'Selected':t},out)
    audit={'scope':'Research technical benchmark only; no GMF or imputation; final refit descriptive','data':'synthetic software fixture' if a.self_test_fixture else 'user-provided; provenance unverified','baseline':'Raw' if a.raw_only else ('supplied T0' if a.baseline_offsets else 'specified HELP + plate, not QC crossfit model selection'),'study_transfer':ta,'repeat_latent':la,'descriptive':summary,'input_sha256':info['input_sha256']};(out/'benchmark_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));print(json.dumps(audit,indent=2,allow_nan=False))
if __name__=='__main__':main()
