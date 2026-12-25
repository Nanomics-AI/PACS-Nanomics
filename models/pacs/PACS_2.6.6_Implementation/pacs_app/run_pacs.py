"""Single customer entry point. Reads real files from a user-specified directory.
No automatic synthetic data or donor generation. See START_HERE_ZH.md.
"""
import os,sys,argparse,json,hashlib,tempfile,traceback,subprocess
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'core'))
import numpy as np,pandas as pd
from prepare_detection import matrix,prepare
from feature_covariates import feature_basis
from pacs import load_config,validate
from routine import run as routine_run
from release_precheck import write as release_precheck

def read_table(path):
    import csv
    sep='\t' if path.suffix.lower() in ('.tsv','.txt') else ','
    with path.open(encoding='utf-8-sig',newline='') as f:head=next(csv.reader(f,delimiter=sep))
    if len(set(head))!=len(head):raise ValueError(f'Duplicate columns: {path.name}')
    return pd.read_csv(path,sep=sep,dtype=str,keep_default_na=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paths(d,c,key,default):
    p=(d/c.get(key,default)).resolve()
    if not p.is_file():raise ValueError(f'Missing {key}: {p}. See templates and START_HERE_ZH.md')
    return p

def prepare_inputs(d,w,profile,mode,fixture=False):
    d=d.resolve();s=d/'input_settings.json'
    if not s.is_file():raise ValueError('input_settings.json required; use templates/input_settings.json and specify the actual scales.')
    c=json.loads(s.read_text(encoding='utf-8-sig'))
    allowed={'protein_file','help_file','metadata_file','protein_scale','help_scale','protein_orientation','help_orientation','help_spike_mode','feature_file','modules_file','detection_design','detection_mode','seed','routine_adaptive_variance','routine_module_penalty','routine_rank_candidates','routine_prediction_validation','routine_qc_plate_guard','routine_repeat_regularization','routine_independent_qc_policy'}
    if set(c)-allowed:raise ValueError(f'Unknown settings: {sorted(set(c)-allowed)}')
    if any(c.get(k) not in ('linear','log2') for k in ['protein_scale','help_scale']):raise ValueError('Explicit protein_scale and help_scale required: linear or log2.')
    pp=paths(d,c,'protein_file','protein.csv');hp=paths(d,c,'help_file','help.csv');mp=paths(d,c,'metadata_file','metadata.csv');files={'protein':pp,'HELP':hp,'metadata':mp,'settings':s}
    known={sha(p) for p in (ROOT/'tests/fixtures').glob('synthetic_*.csv')}
    known.update(sha(p) for p in (ROOT/'tests/converted').rglob('*.csv'))
    known.update(sha(p) for p in (ROOT/'tests/minimum_fixture').glob('*.csv'))
    known.update(sha(p) for p in (ROOT/'tests/sparse_fixture').glob('*.csv'))
    known.update(sha(p) for p in (ROOT/'tests/audit_fixtures').rglob('*.csv'))
    if not fixture and any(sha(p) in known for p in [pp,hp,mp]):raise ValueError('Bundled synthetic fixture is not a real study. For software tests only use --self-test-fixture.')
    y=matrix(pp,c.get('protein_orientation','protein-by-run'),c['protein_scale']);h=matrix(hp,c.get('help_orientation','protein-by-run'),c['help_scale']);m=read_table(mp)
    req={'run_id','role','material_id','plate'}
    if not req<=set(m):raise ValueError(f'Metadata missing columns: {sorted(req-set(m))}')
    if m[list(req)].apply(lambda v:v.str.strip()).eq('').any().any() or m.run_id.duplicated().any():raise ValueError('Metadata run_id, role, material_id, plate cannot be blank or duplicate run IDs.')
    m=m.set_index('run_id');m.role=m.role.str.strip().str.lower();m.role=m.role.replace({'qc':'calibration','pooled_qc':'calibration'})
    if set(y.index)!=set(h.index) or set(y.index)!=set(m.index):raise ValueError(f'Run IDs differ. Protein-only vs HELP: {list(set(y.index)-set(h.index))[:8]}; HELP-only: {list(set(h.index)-set(y.index))[:8]}; protein-only vs metadata: {list(set(y.index)-set(m.index))[:8]}; metadata-only: {list(set(m.index)-set(y.index))[:8]}')
    if set(y.columns)&set(h.columns):raise ValueError('Protein and HELP feature IDs overlap. Remove HELP features from endogenous protein matrix.')
    h=h.loc[y.index];m=m.loc[y.index].copy();m.index.name=y.index.name=h.index.name='run_id'
    if any(',' in x for x in m.material_id):raise ValueError('Material IDs cannot contain comma (reserved for full engine lists).')
    # Fixed HELP input is a physical experimental assertion, not synthetic metadata.
    spike=c.get('help_spike_mode')
    if spike=='fixed':
        if 'spike_log2' in m and (pd.to_numeric(m.spike_log2.replace('', '0'),errors='raise')!=0).any():raise ValueError('Fixed HELP setting conflicts with nonzero spike_log2.')
        m['spike_log2']=0.
    elif spike=='variable':
        if 'spike_log2' not in m or m.spike_log2.eq('').any():raise ValueError('Variable HELP requires known spike_log2=log2(amount/reference amount) per run.')
        m['spike_log2']=pd.to_numeric(m.spike_log2,errors='raise')
        if not np.isfinite(m.spike_log2).all():raise ValueError('spike_log2 must be finite.')
    else:raise ValueError('Set help_spike_mode to fixed or variable, based on actual experiment.')
    if not m.role.eq('study').any() or y.shape[1]<1 or h.shape[1]<1:raise ValueError('At least one study run, protein and HELP feature required.')
    # Keep all-missing proteins; never silently drop them. All-empty study runs should be investigated.
    if mode!='normalization-only' and (m.role.eq('study').sum()<3 or y.shape[1]<3):raise ValueError('Joint mode needs >=3 study runs and >=3 proteins; use normalization-only for smaller studies.')
    if y.loc[m.role.eq('study')].isna().all(axis=1).any():raise ValueError('One or more study runs contain no observed endogenous protein. Check IDs, filters, and acquisition.')
    if 'biological_group' in m:m.biological_group=m.biological_group.replace('',np.nan)
    cfg={};source_roles=['target_adapt','target_validation','joint_gate','variance']
    roles=set(m.role)
    if profile=='routine-qc':
        if not roles<={'study','calibration','evaluation'}:raise ValueError('Routine accepts study, qc/calibration, evaluation only. For other roles use full-calibration profile.')
        q=m[m.role.eq('calibration')];counts=q.material_id.value_counts()
        if len(q)<5 or (counts<3).any():raise ValueError('Routine needs >=5 total repeated QC runs and >=3 runs per QC material. Use same material ID for true aliquots of one pool. Never relabel unrelated patients QC.')
        eligible=h.loc[q.index].notna().mean(0)>=.8
        if not eligible.any():raise ValueError('No HELP feature observed in at least 80% of calibration QC runs. Check peptide IDs and acquisition.')
        effective=q.loc[(h.loc[q.index,eligible].notna().mean(1)>=.8)&y.loc[q.index].notna().any(axis=1)]
        effective_counts=effective.material_id.value_counts().reindex(counts.index,fill_value=0)
        if len(effective)<5 or (effective_counts<3).any():raise ValueError(f'Insufficient effective QC runs: {len(effective)} total, {effective_counts.to_dict()} by material. Need >=5 total, >=3 per material, with >=80% eligible HELP and observed proteins.')
        if not any((y.loc[g.index].notna().sum(0)>=2).any() for _,g in effective.groupby('material_id')):raise ValueError('No shared endogenous protein in repeated QC runs; cannot learn technical response.')
        q=effective
        # Every QC plate must be linked by actual same-material aliquots; one linked pair does not connect an entire cohort.
        graph={k:set() for k in q.plate.unique()}
        for _,g in q.groupby('material_id'):
            levels=set(g.plate)
            for k in levels:graph[k].update(levels)
        reached={next(iter(graph))}
        while True:
            more=reached.union(*(graph[k] for k in reached))
            if more==reached:break
            reached=more
        if len(reached)!=len(graph):raise ValueError('Effective QC plate graph disconnected; supply shared material across all QC plates or analyze connected subsets separately.')
        if q.plate.nunique()>1 and not any(g.plate.nunique()>1 for _,g in q.groupby('material_id')):raise ValueError('QC materials are confounded with plate; provide a common pool across plates or run plates separately.')
    else:
        if not roles<={'study','calibration','evaluation','bridge','unused',*source_roles}:raise ValueError(f'Full calibration role invalid: {roles}')
        for role,key in zip(source_roles,['adapt-donors','validation-donors','gate-donors','variance-donors']):
            ids=m.loc[m.role.eq(role),'material_id'].unique().tolist()
            if role!='variance' or ids:cfg[key]=ids
        if m.loc[m.role.eq('calibration'),'material_id'].nunique()<6:raise ValueError('Full model needs >=6 independent source calibration materials. For a single pooled QC choose routine-qc.')
        for role in source_roles[:3]:
            if m.loc[m.role.eq(role),'material_id'].nunique()<5:raise ValueError(f'Full model needs >=5 independent materials for {role}. Use routine-qc if unavailable.')
        m.loc[m.role.isin(source_roles),'role']='unused'
    for role in ['study','evaluation']:
        if set(m.loc[m.role.eq(role),'material_id'])&set(m.loc[~m.role.eq(role),'material_id']):raise ValueError(f'{role} material overlaps another role; only actual technical replicates share material IDs.')
    w.mkdir(parents=True,exist_ok=True)
    for key,df in [('protein',y),('help-intensity',h),('metadata',m)]:
        p=w/(key+'.csv');df.to_csv(p);cfg[key]=str(p)
    # No fabricated feature values: the disabled feature block is a zero-column table.
    if c.get('feature_file'):
        fp=paths(d,c,'feature_file','feature_covariates.csv');ft=read_table(fp).set_index('protein_id').apply(pd.to_numeric,errors='raise');feature_basis(ft,y.columns);files['feature_covariates']=fp
    else:ft=pd.DataFrame(index=y.columns);ft.index.name='protein_id'
    if c.get('modules_file'):
        fp=paths(d,c,'modules_file','modules.csv');mt=read_table(fp).set_index('protein_id');files['modules']=fp
        if not mt.index.is_unique or set(mt.index)!=set(y.columns) or 'module' not in mt or mt.module.eq('').any():raise ValueError('Modules: exactly one nonblank module for each protein.')
    else:mt=pd.DataFrame({'module':'unassigned'},index=y.columns);mt.index.name='protein_id'
    for key,df in [('feature-covariates',ft),('modules',mt)]:
        p=w/(key+'.csv');df.to_csv(p);cfg[key]=str(p)
    det=c.get('detection_mode','mar');design=None
    if det not in ('mar','calibrated'):raise ValueError('detection_mode must be mar or calibrated.')
    if mode!='normalization-only' and det=='calibrated':
        design=paths(d,c,'detection_design','detection_design.json')
        cfg.update(prepare(cfg['protein'],design,w/'Detection_Inputs'))
        if profile=='routine-qc':
            for domain in ('source','target','validation'):
                pairs=read_table(w/'Detection_Inputs'/f'{domain}-pairs-audit.csv')
                if (set(pairs.assay_run_id)|set(pairs.reference_run_id)) & set(m.index) or set(pairs.material_id)&set(m.material_id):raise ValueError('Independent detection domains overlap cohort acquisitions or materials.')
                if 'donor_id' in m and set(pairs.donor_id)&set(m.donor_id):raise ValueError('Independent detection donors overlap cohort.')
        if not fixture:
            rec=json.loads((w/'Detection_Inputs/detection_input_manifest.json').read_text())['domains']
            if any(r['input_sha256']['reference'] in known for r in rec):raise ValueError('Bundled synthetic reference cannot be used for a real run.')
    elif c.get('detection_design') and mode!='normalization-only':raise ValueError('Detection design supplied but detection_mode is MAR. Set calibrated explicitly or remove design.')
    if profile=='routine-qc':
        av=c.get('routine_adaptive_variance',False);mp=c.get('routine_module_penalty','auto')
        if not isinstance(av,bool) or (mp!='auto' and (type(mp) not in (int,float) or not np.isfinite(mp) or mp<0)):raise ValueError('routine_adaptive_variance must be boolean; routine_module_penalty must be auto or a finite nonnegative number.')
        if mp!='auto' and mp>0 and mode!='normalization-only' and not any((mt.module==j).sum()>=2 for j in mt.module.unique() if j!='unassigned'):raise ValueError('Positive routine_module_penalty needs >=2 proteins in at least one supplied module.')
        ranks=c.get('routine_rank_candidates',[1,2,4,8]); pv=c.get('routine_prediction_validation','anchored')
        if not isinstance(ranks,list) or not ranks or any(type(k)!=int or k not in (1,2,4,8) for k in ranks) or len(set(ranks))!=len(ranks):raise ValueError('routine_rank_candidates must be a nonempty unique subset of [1,2,4,8]')
        if pv not in ('anchored','legacy'):raise ValueError('routine_prediction_validation must be anchored or legacy')
        qpg=c.get('routine_qc_plate_guard',False)
        if type(qpg) is not bool:raise ValueError('routine_qc_plate_guard must be boolean')
        iqc=c.get('routine_independent_qc_policy',False)
        if type(iqc) is not bool:raise ValueError('routine_independent_qc_policy must be boolean')
        if iqc and qpg:raise ValueError('Select only one QC-only replacement policy')
        rrp=c.get('routine_repeat_regularization',False)
        if type(rrp) is not bool:raise ValueError('routine_repeat_regularization must be boolean')
        cfg.update(routine_independent_qc_policy=iqc,routine_repeat_regularization=rrp,routine_qc_plate_guard=qpg,routine_adaptive_variance=av,routine_module_penalty=mp,routine_rank_candidates=ranks,routine_prediction_validation=pv)
    elif set(c)&{'routine_adaptive_variance','routine_module_penalty','routine_rank_candidates','routine_prediction_validation','routine_qc_plate_guard','routine_repeat_regularization','routine_independent_qc_policy'}:raise ValueError('Routine-specific settings require routine-qc profile.')
    cfg.update(mode=mode,seed=int(c.get('seed',183)),**{'detection-mode':det});conf=w/'resolved_config.json';conf.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    info={'profile':profile,'analysis_mode':mode,'detection_mode':det if mode!='normalization-only' else 'not used','runs':len(y),'study_runs':int(m.role.eq('study').sum()),'proteins':y.shape[1],'HELP_features':h.shape[1],'roles':m.role.value_counts().to_dict(),'feature_covariates_supplied':bool(c.get('feature_file')),'modules_supplied':bool(c.get('modules_file')),'help_spike_mode':spike,'input_sha256':{k:sha(v) for k,v in files.items()},'fixture':fixture,'low_HELP_coverage_runs':int((h.notna().mean(1)<.8).sum())}
    if profile=='full-calibration':validate(load_config(conf,mode,detection_mode=det),False,mode,det)
    (w/'input_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8');return y,h,m,cfg,conf,info

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',action='version',version='PACS 2.6.6rc1');p.add_argument('--input',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--profile',choices=['auto','routine-qc','full-calibration','covariate-gmf','unified-gmf'],default='auto');p.add_argument('--mode',choices=['normalization-only','joint-normalization','joint-imputation'],default=None);p.add_argument('--routine-joint-update',choices=['guarded','fixed','legacy-qc','hybrid','help-guided','fingerprint','pooled'],default='guarded',help='Routine joint: repeated-material transfer (guarded), 1.9 QC-only selection (legacy-qc), fixed offsets, or opt-in hybrid repeat/transfer or HELP-guided latent research candidate.');p.add_argument('--strict-validation',action='store_true',help='Exit 3 if scientific release evidence is missing or failed; research outputs preserved.');p.add_argument('--check',action='store_true');p.add_argument('--self-test-fixture',action='store_true',help='Label software test inputs only, never customer data.');p.add_argument('--fit-reference',action='store_true');p.add_argument('--apply-reference',type=Path);p.add_argument('--reference-rank',type=int,default=0);a=p.parse_args()
    if a.fit_reference or a.apply_reference is not None:
        if a.fit_reference and a.apply_reference is not None:p.error('Choose fit or apply reference')
        if a.output is None or a.check or a.strict_validation:p.error('Reference research requires --output and does not support --check/--strict-validation')
        if not 0<=a.reference_rank<=8:p.error('Reference rank must be 0..8')
        from frozen_reference import fit_reference,apply_reference
        if a.fit_reference:fit_reference(a.input,a.output,a.reference_rank,a.self_test_fixture)
        else:apply_reference(a.input,a.apply_reference,a.output,a.mode or 'joint-imputation',a.self_test_fixture)
        print('REFERENCE RESEARCH COMPLETE');return
    if a.profile=='auto':
        settings=json.loads((a.input/'input_settings.json').read_text(encoding='utf-8-sig'))
        meta=read_table(a.input/settings.get('metadata_file','metadata.csv'))
        has_qc='role' in meta and meta.role.str.lower().isin(['qc','calibration','pooled_qc']).any()
        has_help=settings.get('help_file','help.csv') is not None
        if has_help and has_qc:a.profile='routine-qc'
        elif not has_help and not has_qc:a.profile='covariate-gmf'
        else:a.profile='unified-gmf'
    if a.mode is None:a.mode='normalization-only' if a.profile=='full-calibration' else 'joint-normalization'
    if a.profile=='unified-gmf' and a.check:
        from unified_gmf import read_inputs,make_design
        c,y,h,m,Z,files=read_inputs(a.input,a.self_test_fixture);*_,audit,outside=make_design(m,h,c)
        print(json.dumps(audit,indent=2));print('INPUT CHECK PASSED — structural checks only');return
    if a.profile=='covariate-gmf' and a.check:
        with tempfile.TemporaryDirectory() as tmp:
            from covariate_gmf import run_noanchor
            run_noanchor(a.input,Path(tmp),'normalization-only',a.self_test_fixture)
        print('INPUT CHECK PASSED — covariate GMF structural and fit checks only');return
    if not a.check and a.output is None:p.error('--output required for analysis')
    if a.check:
        with tempfile.TemporaryDirectory() as tmp:
            *_,info=prepare_inputs(a.input,Path(tmp),a.profile,a.mode,a.self_test_fixture);print(json.dumps(info,indent=2));print('INPUT CHECK PASSED — structural checks only')
        return
    out=a.output.resolve();d=a.input.resolve()
    if out==d or out in d.parents:raise ValueError('Output must be a new directory separate from input.')
    if out.exists() and any(out.iterdir()):raise ValueError('Output already contains files; choose a new directory.')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run_status.json').write_text(json.dumps({'status':'running','requested_mode':a.mode},indent=2),encoding='utf-8')
    try:
        if a.profile=='unified-gmf':
            from unified_gmf import run_unified
            run_unified(d,out,a.mode,a.self_test_fixture)
        elif a.profile=='covariate-gmf':
            from covariate_gmf import run_noanchor
            run_noanchor(d,out,a.mode,a.self_test_fixture)
        else:
            y,h,m,c,conf,info=prepare_inputs(d,out/'Prepared_Inputs',a.profile,a.mode,a.self_test_fixture);print(json.dumps(info,indent=2),flush=True)
        if a.profile=='routine-qc':
            manifest=routine_run(y,h,m,c,out,a.mode,int(c['seed']),a.self_test_fixture,a.routine_joint_update)
            manifest['input_sha256']=info['input_sha256'];(out/'release_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            release_precheck(out,manifest)
            if manifest.get('completion_status')=='partial':
                (out/'run_status.json').write_text(json.dumps({'status':'partial','requested_mode':a.mode,'completed_mode':manifest['mode'],'reason':manifest.get('gmf_error')},indent=2),encoding='utf-8')
                print('PARTIAL: normalization report saved; requested GMF was not completed. See release_manifest.json and primary/tuning.csv',file=sys.stderr);sys.exit(2)
        elif a.profile=='full-calibration':
            cmd=[sys.executable,str(ROOT/'core/pacs.py'),'--config',str(conf),'--output',str(out/'Full_Results'),'--mode',a.mode,'--detection-mode',c['detection-mode']]
            if a.self_test_fixture:cmd+=['--synthetic-test']
            subprocess.run(cmd,check=True)
            legacy=json.loads((out/'Full_Results'/'release_manifest.json').read_text());legacy['requested_mode']=a.mode;legacy['completion_status']='complete';release_precheck(out,legacy)
        review=json.loads((out/'release_precheck.json').read_text())
        if a.strict_validation and not review['approved']:
            (out/'run_status.json').write_text(json.dumps({'status':'scientific_release_blocked','software_status':'complete','requested_mode':a.mode,'release_status':review['status']},indent=2),encoding='utf-8')
            print('RELEASE BLOCKED: research outputs preserved. See release_precheck.json',file=sys.stderr);sys.exit(3)
        (out/'run_status.json').write_text(json.dumps({'status':'complete','requested_mode':a.mode,'scientific_release_status':review['status']},indent=2),encoding='utf-8')
        print('DONE: '+str(out),flush=True)
    except Exception as ex:
        (out/'run_status.json').write_text(json.dumps({'status':'failed','requested_mode':a.mode,'error':str(ex),'traceback':traceback.format_exc()},indent=2),encoding='utf-8')
        raise

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('PACS ERROR: '+str(e),file=sys.stderr);traceback.print_exc();sys.exit(1)
