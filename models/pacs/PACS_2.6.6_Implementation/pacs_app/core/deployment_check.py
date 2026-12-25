"""Input preflight and stored demonstration integrity check; not scientific certification."""
import argparse, json, sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from pacs import ROOT, load_config, validate, verify, KEYS, digest
from feature_covariates import feature_basis

def check(config, variance=False, mode=None,detection_mode=None):
    c=load_config(config.resolve(),mode,detection_mode=detection_mode);mode=mode or c.get('mode','joint-imputation');detection_mode=detection_mode or c.get('detection-mode','calibrated')
    if variance and 'variance-donors' not in c: raise ValueError('variance-donors required')
    y,h,m,warnings=validate(c,variance,mode,detection_mode)
    ft=pd.read_csv(c['feature-covariates'],index_col=0,dtype={0:str,"material_id":str,"plate":str,"donor_id":str})
    z,_=feature_basis(ft,y.columns)
    mod=pd.read_csv(c['modules'],index_col=0,dtype={0:str,"material_id":str,"plate":str,"donor_id":str})
    if not mod.index.is_unique or set(mod.index)!=set(y.columns) or 'module' not in mod: raise ValueError('Module IDs or module column mismatch')
    roles=m.role.value_counts().to_dict()
    cal=m[m.role.eq('calibration')]
    within=cross=0
    for _,g in cal.groupby('material_id'):
        a=g.plate.to_numpy(); i,j=np.triu_indices(len(a),1); within+=int((a[i]==a[j]).sum()); cross+=int((a[i]!=a[j]).sum())
    if min(within,cross)==0: raise ValueError('Calibration must include same- and cross-plate replicate contrasts')
    st=m.role.eq('study')
    if (h.loc[st].notna().mean(1)<.8).any(): warnings.append('Some study runs have <80% HELP coverage; correction may be unsupported.')
    if y.loc[st].isna().all(axis=0).any(): warnings.append('Some study features entirely missing; do not force imputation.')
    return c,y,m,dict(status='input_structure_passed',runs=len(y),features=y.shape[1],HELP_features=h.shape[1],feature_rank=z.shape[1],roles=roles,calibration_pairs={'within':within,'cross':cross},warnings=warnings)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,default=ROOT/'example_config.json');p.add_argument('--variance',action='store_true');p.add_argument('--detection-mode',choices=['calibrated','mar']);p.add_argument('--mode',choices=['normalization-only','joint-normalization','joint-imputation']);p.add_argument('--verify-output',type=Path);a=p.parse_args()
    c,y,m,r=check(a.config,a.variance,a.mode,a.detection_mode)
    r['python']=sys.version.split()[0];r['dependencies']={k:version(k) for k in ['numpy','pandas','scipy','scikit-learn','matplotlib']}
    if a.verify_output:
        out=a.verify_output.resolve();man=json.loads((out/'release_manifest.json').read_text())
        if man['input_sha256']!={k:digest(c[k]) for k in man['input_sha256']}:raise ValueError('Output manifest input hashes mismatch')
        r['output_integrity']=verify(y,m,out/'primary')
        r['reported_technical_gate']=man['independent_technical_gate'];r['reported_convergence']=man['primary_audit']['converged']
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
