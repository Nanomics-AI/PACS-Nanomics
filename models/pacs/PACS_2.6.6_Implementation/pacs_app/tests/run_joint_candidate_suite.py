"""Rerun new Routine candidate tests. Synthetic software fixtures only."""
import sys,subprocess,argparse,json
from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
jobs=[('sparse_norm','sparse_fixture','normalization-only'),('sparse_joint','sparse_fixture','joint-normalization'),('sparse_imp','sparse_fixture','joint-imputation'),('positive','audit_fixtures/joint_positive','joint-imputation'),('confounded','audit_fixtures/joint_confounded','joint-normalization'),('confounded_imp','audit_fixtures/joint_confounded','joint-imputation'),('mixed_recovery','audit_fixtures/mixed_recovery','joint-normalization')]
for name,folder,mode in jobs:
 with (out/(name+'.log')).open('w') as f:subprocess.run([sys.executable,str(root/'run_pacs.py'),'--input',str(root/'tests'/folder),'--mode',mode,'--self-test-fixture','--output',str(out/name)],stdout=f,stderr=subprocess.STDOUT,check=True)
 assert json.loads((out/name/'run_status.json').read_text())['status']=='complete'
assert json.loads((out/'positive/primary/joint_update_audit.json').read_text())['accepted']
assert json.loads((out/'confounded/primary/joint_update_audit.json').read_text())['accepted']
assert json.loads((out/'mixed_recovery/primary/joint_update_audit.json').read_text())['accepted']
for n in ['technical_offsets.csv','normalized_observed.csv']:
 x,y=[pd.read_csv(out/d/'primary'/n,index_col=0) for d in ['sparse_joint','sparse_imp']];assert np.allclose(x,y,rtol=0,atol=0,equal_nan=True)
for n in ['technical_offsets.csv','normalized_observed.csv']:
 x,y=[pd.read_csv(out/d/'primary'/n,index_col=0) for d in ['confounded','confounded_imp']];assert np.allclose(x,y,rtol=0,atol=0,equal_nan=True)
print('New Routine candidate suite completed. Synthetic software tests only.')
