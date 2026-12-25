"""Compare PACS 2.0–2.3 *policy switches* on identical prepared inputs.
Not literal historical binary replay. Runs the actual local CLI and records failures.
"""
import argparse,sys,json,subprocess,time,hashlib
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
POLICIES={'2.0_guarded':'guarded','2.1_hybrid':'hybrid','2.2_help_guided':'help-guided','2.3_fingerprint':'fingerprint'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['joint-normalization','joint-imputation'],default='joint-imputation');p.add_argument('--policies',nargs='+',choices=list(POLICIES),default=list(POLICIES));p.add_argument('--timeout',type=float,default=None,help='Optional maximum seconds per policy; timeouts are failures.');a=p.parse_args()
    source=a.input.resolve();out=a.output.resolve()
    if source==out or source in out.parents or out in source.parents:raise ValueError('Input and output must be disjoint')
    out.mkdir(parents=True,exist_ok=False);rows=[];ref=None
    for label in a.policies:
        dest=out/label;cmd=[sys.executable,str(ROOT/'run_pacs.py'),'--input',str(source),'--profile','routine-qc','--mode',a.mode,'--routine-joint-update',POLICIES[label],'--output',str(dest)];start=time.monotonic();row={'policy':label,'switch':POLICIES[label],'status':'failed'}
        with (out/f'{label}.log').open('w',encoding='utf-8') as log:
            try:proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout);row['exit_code']=proc.returncode
            except subprocess.TimeoutExpired:row['exit_code']='timeout'
        row['seconds']=time.monotonic()-start
        if row['exit_code']==0:
            try:
                m=json.loads((dest/'Prepared_Inputs'/'input_manifest.json').read_text());hashes=m['input_sha256'];row['input_match']=ref is None or hashes==ref
                if ref is None:ref=hashes
                if not row['input_match']:raise ValueError('Inputs differ between policies')
                pr=dest/'primary';off=pd.read_csv(pr/'technical_offsets.csv',index_col=0);norm=pd.read_csv(pr/'normalized_observed.csv',index_col=0);y=pd.read_csv(dest/'Prepared_Inputs'/'protein.csv',index_col=0)
                assert off.index.equals(y.index) and off.columns.equals(y.columns) and norm.index.equals(y.index) and norm.columns.equals(y.columns)
                assert np.isfinite(off).all().all() and np.array_equal(np.isfinite(norm),np.isfinite(y)) and np.allclose(norm,y-off,atol=1e-10,rtol=0,equal_nan=True)
                row['offset_sha256']=hashlib.sha256((pr/'technical_offsets.csv').read_bytes()).hexdigest();row['normalized_sha256']=hashlib.sha256((pr/'normalized_observed.csv').read_bytes()).hexdigest()
                if (pr/'study_material_summary.csv').exists():
                    s=pd.read_csv(pr/'study_material_summary.csv',index_col=0);row.update({k:float(v) for k,v in s.loc['PACS'].items() if np.isfinite(v)})
                if (pr/'heldout.csv').exists():
                    q=pd.read_csv(pr/'heldout.csv');q=q[q.model.eq('Selected predictor')]
                    for _,v in q.iterrows():row[f'{v["mask"]}_rmse']=v.rmse;row[f'{v["mask"]}_masked']=v.masked;row[f'{v["mask"]}_coverage']=v.prediction_coverage
                if (pr/'joint_update_audit.json').exists():
                    z=json.loads((pr/'joint_update_audit.json').read_text());row['selection_reason']=z.get('reason','');row['accepted_families']=';'.join(k for k in ['study_transfer','repeat_latent','hybrid_repeat','help_guided_repeat','help_fingerprint'] if z.get(k,{}).get('accepted'))
                row['status']='completed'
            except Exception as e:row['error']=str(e);row['status']='verification_failed'
        rows.append(row);pd.DataFrame(rows).to_csv(out/'policy_comparison.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));return 0 if all(r['status']=='completed' for r in rows) else 2
if __name__=='__main__':raise SystemExit(main())
