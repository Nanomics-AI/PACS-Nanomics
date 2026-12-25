"""Regression runner: software fixtures ONLY, never use as customer calibration."""
from pathlib import Path
import argparse,subprocess,sys,json,csv
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--full',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    f=ROOT/'tests/audit_fixtures'; s=ROOT/'tests/sparse_fixture'
    jobs=[('sparse_norm',s,'normalization-only',0),('sparse_joint',s,'joint-normalization',0),('sparse_imputation',s,'joint-imputation',0),('minimum',ROOT/'tests/minimum_fixture','normalization-only',0),('edge_partial',f/'edge_partial','joint-imputation',2),('disconnected',f/'disconnected','joint-imputation',0),('constant_qc',f/'constant_qc','normalization-only',0)]
    jobs += [(x,f/x,'normalization-only',1) for x in ['bad_qc_coverage','no_shared_qc_protein','duplicate_run','disconnected_qc']]
    if a.full:jobs += [('full_no_eval',f/'full_no_eval','normalization-only',0),('full_mixed_joint',ROOT/'tests/converted/full_calibrated','joint-normalization',0),('full_mixed_impute',ROOT/'tests/converted/full_calibrated','joint-imputation',0)]
    rows=[]
    for name,folder,mode,expected in jobs:
        cmd=[sys.executable,str(ROOT/'run_pacs.py'),'--input',str(folder),'--mode',mode,'--self-test-fixture']
        if name.startswith('full_'):cmd+=['--profile','full-calibration']
        else:cmd+=['--routine-joint-update','fixed']
        cmd+=['--check'] if expected==1 else ['--output',str(out/name)]
        with (out/(name+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        ok=r.returncode==expected;rows.append((name,expected,r.returncode,ok));print(name,'PASS' if ok else 'FAIL',flush=True)
    with (out/'results.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['test','expected_exit','actual_exit','pass']);w.writerows(rows)
    if not all(r[-1] for r in rows):raise SystemExit(1)
    def read(d,n):return pd.read_csv(out/d/'primary'/n,index_col=0)
    for name in ('normalized_observed.csv','technical_offsets.csv'):
        assert np.allclose(read('sparse_norm',name),read('sparse_joint',name),rtol=0,atol=0,equal_nan=True)
        assert np.allclose(read('sparse_norm',name),read('sparse_imputation',name),rtol=0,atol=0,equal_nan=True)
    assert json.loads((out/'edge_partial/run_status.json').read_text())['status']=='partial'
    assert not (out/'edge_partial/primary/study_imputed.csv').exists()
    assert json.loads((out/'constant_qc/release_manifest.json').read_text())['primary_audit']['base']=='No correction'
    assert json.loads((out/'disconnected/release_manifest.json').read_text())['reporting']['imputed']==0
    if a.full:
        for n in ('normalized_observed.csv','technical_offsets.csv'):
            assert np.allclose(read('full_mixed_joint/Full_Results',n),read('full_mixed_impute/Full_Results',n),rtol=0,atol=0,equal_nan=True)
        assert json.loads((out/'full_no_eval/Full_Results/release_manifest.json').read_text())['independent_technical_gate'] is None
    print('All regression assertions passed (software fixture scope only).')
if __name__=='__main__':main()
