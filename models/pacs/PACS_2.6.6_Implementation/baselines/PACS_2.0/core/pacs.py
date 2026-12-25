"""PACS 1.0 RC1: single entry point for the integrated research release."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from calibration import check_inputs

ROOT=Path(__file__).resolve().parent
KEYS=['protein','help-intensity','metadata','feature-covariates','modules','source-ref','source-missing','target-ref','target-missing','validation-ref','validation-missing']
DETECTION_KEYS=KEYS[5:]
GROUP_KEYS=['source-groups','target-groups','validation-groups']
DONORS=['adapt-donors','validation-donors','gate-donors']

from io_safe import read_indexed as read
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_config(path,mode=None,prepare=False,detection_mode=None):
    c=json.loads(path.read_text()); mode=mode or c.get('mode','joint-imputation'); detection_mode=detection_mode or c.get('detection-mode','calibrated'); required=set(KEYS[:5]+DONORS) if prepare or mode=='normalization-only' or detection_mode=='mar' else set(KEYS+DONORS)
    if not required<=set(c): raise ValueError(f'Missing config fields: {sorted(required-set(c))}')
    if set(c)-set(KEYS+DONORS+GROUP_KEYS)-{'seed','variance-donors','mode','detection-mode'}: raise ValueError('Unknown config keys')
    for k in KEYS+GROUP_KEYS:
        if k not in c or ((mode=='normalization-only' or detection_mode=='mar') and k in DETECTION_KEYS+GROUP_KEYS): continue
        c[k]=str((path.parent/c[k]).resolve());
        if not Path(c[k]).is_file(): raise FileNotFoundError(c[k])
    for k in DONORS+(['variance-donors'] if 'variance-donors' in c else []):
        if not isinstance(c[k],list) or len(c[k])!=len(set(map(str,c[k]))): raise ValueError(f'{k} requires unique IDs in a JSON array')
        c[k]=','.join(map(str,c[k]))
    return c

def validate(c,variance,mode='joint-imputation',detection_mode='calibrated'):
    use_refs=mode!='normalization-only' and detection_mode=='calibrated'
    y,h,m=check_inputs(*[read(c[k]) for k in ['protein','help-intensity','metadata']]); st=m.role.eq('study'); ev=m.role.eq('evaluation'); ca=m.role.eq('calibration'); br=m.role.eq('bridge')
    if set(m.loc[st,'material_id'])&set(m.loc[~st,'material_id']): raise ValueError('Study material overlaps nonstudy roles')
    if set(m.loc[ev,'material_id'])&set(m.loc[~ev,'material_id']): raise ValueError('Evaluation material overlaps other roles')
    groups=[set(c[k].split(',')) for k in DONORS+(['variance-donors'] if variance else [])]
    exclusive=set(m.loc[m.role.eq('unused'),'material_id'])-set(m.loc[~m.role.eq('unused'),'material_id'])
    for i,s in enumerate(groups):
        if len(s)<5 or not s<=exclusive or any(s&t for t in groups[:i]): raise ValueError('Require disjoint exclusively unused donor sets of >=5 materials')
        if (m.loc[m.material_id.isin(s)].groupby('material_id').size()<2).any(): raise ValueError('Donor replicate missing')
    if m.loc[ca,'material_id'].nunique()<6: raise ValueError('RC1 requires >=6 source calibration materials')
    from calibration import pair_rows
    mm=m.copy();mm['role']='unused';mm.loc[ca,'role']='evaluation'
    if {scope for _,scope,_ in pair_rows(y,mm)}!={'within','cross'}:raise ValueError('Full source calibration requires observed same-material protein pairs within and across plates.')
    eligible=h.loc[ca].notna().mean(0)>=.8
    if eligible.sum()<2:raise ValueError('Full model requires >=2 HELP features observed in >=80% of source QC runs.')
    if (h.loc[:,eligible].notna().mean(1)<.8).any():raise ValueError('Full model cannot fit runs below 80% coverage of eligible source HELP; review run QC or use routine-qc with explicit withholding.')
    for a in (['source','target','validation'] if use_refs else []):
        x,d=read(c[a+'-ref']),read(c[a+'-missing']);
        if not all(v.index.is_unique and v.columns.is_unique for v in [x,d]) or set(x.index)!=set(d.index) or set(x.columns)!=set(d.columns) or set(x.columns)!=set(y.columns): raise ValueError('Detection reference mismatch: '+a)
        if not d.isin([0,1]).all().all() or not np.isfinite(x.to_numpy(float)).all() or len(x)<9: raise ValueError('Detection references require >=9 complete finite pre-censoring measurements and binary masks')
    if use_refs:
        for a in ['source','target','validation']:
            if a+'-groups' in c:
                gr=read(c[a+'-groups']); ref=read(c[a+'-ref']);
                if not gr.index.is_unique or set(gr.index)!=set(ref.index) or 'donor_id' not in gr or gr.donor_id.isna().any() or gr.donor_id.nunique()<3: raise ValueError('Invalid detection donor groups: '+a)
    if use_refs and len({digest(c[a+'-ref']) for a in ['source','target','validation']})!=3: raise ValueError('Identical detection reference files are not independent')
    warnings=['Caller must verify independence of donors and detection runs; content checks cannot establish provenance.','No known-mixture biological truth provided; clinical/commercial release blocked.']
    if m.loc[ev,'material_id'].nunique()<3: warnings.append('Fewer than 3 independent evaluation materials')
    if (~m.loc[st,'plate'].isin(m.loc[ca|br,'plate'])).any(): warnings.append('Study plate lacks calibration/bridge support')
    return y,h,m,warnings

def execute(script,args,log):
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    with log.open('w') as f:
        r=subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f'{script} failed; see {log}')

def verify(y,m,p):
    t=read(p/'technical_offsets.csv');n=read(p/'normalized_observed.csv');i=read(p/'study_imputed.csv') if (p/'study_imputed.csv').exists() else None;st=m.role.eq('study');Y=y.loc[st];
    if not (t.index.equals(y.index) and n.index.equals(y.index) and t.columns.equals(y.columns) and n.columns.equals(y.columns) and (i is None or (i.index.equals(Y.index) and i.columns.equals(Y.columns)))):raise ValueError('Output alignment failure')
    obs=Y.notna().to_numpy();
    if (i is not None and np.isinf(i.to_numpy()).any()) or not np.isfinite(t.to_numpy()).all() or not n.isna().equals(y.isna()) or not np.allclose(n.to_numpy(),(y-t).to_numpy(),atol=1e-10,rtol=0,equal_nan=True) or (i is not None and not np.allclose(i.to_numpy()[obs],n.loc[st].to_numpy()[obs],atol=1e-10,rtol=0)): raise ValueError('Output invariant failure')
    return dict(observed_preserved=True,missing_mask_preserved=True,finite_offsets=True,study_runs=int(st.sum()),features=y.shape[1],native_missing=int((~obs).sum()),unfilled_native=int((~obs).sum() if i is None else (~obs&~np.isfinite(i.to_numpy())).sum()),imputation_exported=i is not None)

def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_mutually_exclusive_group(required=True);s.add_argument('--demo',action='store_true');s.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--variance',action='store_true',help='Optional VarianceSeparation research outputs');p.add_argument('--predictive',action='store_true',help='Optional PredictiveCalibration research outputs');p.add_argument('--mode',choices=['normalization-only','joint-normalization','joint-imputation']);p.add_argument('--detection-mode',choices=['calibrated','mar'],help='Explicit MAR-only GMF when no independent detection references exist');p.add_argument('--synthetic-test',action='store_true',help='Explicitly label custom synthetic fixtures; never for real analysis');p.add_argument('--detection-design',type=Path,help='Build reference/missing pairs from independent measurements'); a=p.parse_args();c=load_config(ROOT.parent/'tests'/'legacy_example_config.json' if a.demo else a.config.resolve(),a.mode,prepare=bool(a.detection_design),detection_mode=a.detection_mode);
    mode=a.mode or c.get('mode','joint-imputation');detection_mode=a.detection_mode or c.get('detection-mode','calibrated');use_refs=mode!='normalization-only' and detection_mode=='calibrated'
    if detection_mode not in ['calibrated','mar']:p.error('Unknown detection mode')
    if detection_mode=='mar' and (a.variance or a.predictive or a.detection_design):p.error('MAR-only mode cannot use detection-design or optional calibrated research branches')
    if mode not in ['normalization-only','joint-normalization','joint-imputation']:p.error('Unknown mode')
    if mode!='joint-imputation' and (a.variance or a.predictive):p.error('Research imputation branches require joint-imputation mode')
    if a.variance and 'variance-donors' not in c: p.error('--variance requires variance-donors in config')
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()):p.error('Output must be new or empty; never overwrite existing run')
    out.mkdir(parents=True,exist_ok=True);
    if a.detection_design:
        if a.demo or mode=='normalization-only':p.error('--detection-design requires a non-demo joint mode')
        if any(k in c for k in DETECTION_KEYS+GROUP_KEYS):p.error('Provide either detection-design or prebuilt detection files, not both')
        from prepare_detection import prepare
        c.update(prepare(c['protein'],a.detection_design,out/'Detection_Inputs'))
    y,h,m,warnings=validate(c,a.variance,mode,detection_mode)
    if a.detection_design:
        resolved=dict(c);resolved['mode']=mode
        for k in DONORS+(['variance-donors'] if 'variance-donors' in c else []):resolved[k]=c[k].split(',')
        (out/'Detection_Inputs/resolved_config.json').write_text(json.dumps(resolved,indent=2))
        warnings.append('Detection references are caller-supplied independent measurements or expected raw-scale proxies, not known missing truth; proxy measurement error can bias detection estimates.')
    if use_refs and not (a.demo or a.synthetic_test):
        known={digest(ROOT.parent/'tests'/'fixtures'/('synthetic_'+k.replace('-','_')+'.csv')) for k in DETECTION_KEYS}
        if any(digest(c[k]) in known for k in DETECTION_KEYS if k.endswith('-ref')):raise ValueError('Synthetic demonstration reference cannot be used in a non-demo run')
        if a.detection_design:
            records=json.loads((out/'Detection_Inputs/detection_input_manifest.json').read_text())['domains']
            if any(r['input_sha256']['reference'] in known for r in records):raise ValueError('Synthetic demonstration reference cannot be used in a non-demo run')
    if mode!='normalization-only':warnings.append('Natural missing estimates across disconnected sample-protein observation blocks are withheld in the primary output; sparse within-block estimates still require scientific validation.')
    if mode!='normalization-only' and detection_mode=='mar':warnings.append('Explicit MAR-only mode: no intensity-dependent detection likelihood; MNAR values may be biased.')
    active=KEYS+[k for k in GROUP_KEYS if k in c] if use_refs else KEYS[:5];primary=out/'primary';seed=int(c.get('seed',183));args=[]
    for k in active+DONORS+(['variance-donors'] if a.variance else []):args+=['--'+k,c[k]]
    execute('engine.py',args+['--output',str(primary),'--seed',str(seed),'--mode',mode,'--detection-mode',detection_mode],out/'core.log');integrity=verify(y,m,primary);audit=json.loads((primary/'audit.json').read_text());
    if mode!='normalization-only' and not audit['converged']:raise RuntimeError('Primary optimizer failed convergence')
    flags=read(primary/'technical_support_flags.csv'); flags=flags.loc[m.index[m.role.eq('study')]]; 
    support={k:int(flags[k].sum()) for k in ['standard_outside_support','robust_outside_support','unseen_plate_without_bridge']}
    if any(support.values()):warnings.append('Some study samples are outside source calibration support; correction not validated there')
    e=pd.read_csv(primary/'independent_technical_evaluation.csv');w=e.pivot(index=['material_id','scope'],columns='model',values='rmse').dropna(); summary=w.groupby(level='scope').mean().reindex(columns=['Raw','SourceRobust','TargetAdaptive','PACS']);summary.to_csv(out/'independent_technical_summary.csv');
    counts=w.groupby(level='scope').size().to_dict(); assessable=set(summary.index)=={'within','cross'} and all(counts.get(k,0)>=3 for k in ['within','cross']); tech_gate=bool((summary.PACS<=summary.SourceRobust+1e-12).all() and (summary.PACS<=summary.TargetAdaptive+1e-12).all()) if assessable else None;
    if not tech_gate:warnings.append('Independent technical comparison does not meet both-scope noninferiority vs SourceRobust and TargetAdaptive or lacks >=3 materials per scope')
    optional={}
    if a.variance:
        optional['VarianceSeparation']=audit['variance_research'];
        for f in ['split_abundance_candidate','floor_measurement_candidate','floor_abundance_candidate']:
            x=read(primary/(f+'.csv'));o=m.role.eq('study');obs=y.loc[o].notna().to_numpy();assert np.allclose(x.to_numpy()[obs],read(primary/'normalized_observed.csv').loc[o].to_numpy()[obs],atol=1e-10,rtol=0)
    if a.predictive:
        pred=out/'predictive_research';args=[]
        for k in ['protein','metadata','feature-covariates','source-ref','source-missing','target-ref','target-missing']:args+=['--'+k,c[k]]
        execute('predictive_research.py',args+['--offset',str(primary/'technical_offsets.csv'),'--output',str(pred),'--seed',str(seed)],out/'predictive.log');optional['PredictiveCalibration']=json.loads((pred/'audit.json').read_text());
        if not optional['PredictiveCalibration']['converged']:raise RuntimeError('Optional predictive model did not converge')
        for f in ['legacy_matched_imputed','crossfit_candidate_imputed']:
            x=read(pred/(f+'.csv'));o=m.role.eq('study');obs=y.loc[o].notna().to_numpy();assert np.allclose(x.to_numpy()[obs],read(primary/'normalized_observed.csv').loc[o].to_numpy()[obs],atol=1e-10,rtol=0)
    manifest={'version':'PACS Real Data 1.5 / full calibration' ,'mode':mode,'detection_mode':'not used' if mode=='normalization-only' else detection_mode,'status':'research release only; biological validation pending','data':'synthetic demo' if a.demo else 'synthetic test fixture' if a.synthetic_test else 'user provided; provenance unverified','primary_engine':'Calibration only' if mode=='normalization-only' else 'PACS adaptive joint GMF','primary_audit':audit,'integrity':integrity,'independent_technical_gate':tech_gate,'matched_material_counts':counts,'study_support_flags':support,'optional_research':optional,'warnings':warnings,'input_sha256':{k:digest(c[k]) for k in active},'detection_preparation':'Detection_Inputs/detection_input_manifest.json' if a.detection_design else None,'detection_source_cv':'donor-grouped' if use_refs and 'source-groups' in c else 'row-based legacy' if use_refs else 'not used','seed':seed,'primary_outputs':{'normalized':'primary/normalized_observed.csv','imputed':'primary/study_imputed.csv' if mode=='joint-imputation' else None,'offsets':'primary/technical_offsets.csv'}}
    from reporting import export_report
    if integrity['imputation_exported'] != (mode=='joint-imputation'): raise ValueError('Mode/output mismatch')
    manifest['reporting']=export_report(y,h,m,c,out,manifest)
    (out/'release_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
