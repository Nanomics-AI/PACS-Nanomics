"""Independent, three-mode deployment verification. No scientific certification.
Run on your actual four-file PACS input directory; never creates reference data.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, time, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'core'))
from io_safe import read_indexed

MODES={'norm':'normalization-only','joint':'joint-normalization','imp':'joint-imputation'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def check(test,condition):
    if not condition:raise AssertionError(test)
def aligned(a,b,label):
    check(label+' IDs',a.index.equals(b.index) and a.columns.equals(b.columns))
def close(a,b):return np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)
def verify(roots, profile='routine-qc'):
    info={}; matrices={}; hashes={}
    for key,folder in roots.items():
        manifest=folder/'Prepared_Inputs'/'input_manifest.json'
        meta=read_indexed(folder/'Prepared_Inputs'/'metadata.csv');raw=read_indexed(folder/'Prepared_Inputs'/'protein.csv')
        hashes[key]=json.loads(manifest.read_text())['input_sha256'];study=meta.index[meta.role.eq('study')]
        stat=json.loads((folder/'run_status.json').read_text());check(key+' complete',stat['status']=='complete' and stat['requested_mode']==MODES[key])
        root=folder/'Full_Results' if profile=='full-calibration' else folder;p=root/'primary'
        n=read_indexed(p/'normalized_observed.csv');t=read_indexed(p/'technical_offsets.csv');aligned(raw,n,key+' normalized');aligned(raw,t,key+' offsets')
        r=raw.to_numpy(float);v=n.to_numpy(float);o=t.to_numpy(float);obs=np.isfinite(r)
        check(key+' finite offsets',np.isfinite(o).all());check(key+' unchanged observed mask',np.array_equal(np.isfinite(v),obs) and not np.isinf(v).any());check(key+' Y-T identity',close(r-o,v))
        count=0
        if key=='imp':
            i=read_indexed(p/'study_imputed.csv');aligned(n.loc[study],i,key+' imputed');a=i.to_numpy(float);b=n.loc[study].to_numpy(float);valid=np.isfinite(b)
            check(key+' preserves observed',close(a[valid],b[valid]));check(key+' finite or missing',not np.isinf(a).any());count=int((~valid&np.isfinite(a)).sum())
        else:check(key+' no imputed export',not (p/'study_imputed.csv').exists())
        for report in (['primary/covariate_gmf_audit.json','primary/sample_intensity.png','primary/study_PCA.png'] if profile=='covariate-gmf' else ['PACS_Protein_Quantification.xlsx','PACS_Analysis_Report.html','PACS_Analysis_Report.pdf']):
            q=root/report;check(key+' report '+report,q.is_file() and q.stat().st_size>0)
            if report.endswith('.xlsx'):
                with zipfile.ZipFile(q) as z:check(key+' workbook CRC',z.testzip() is None)
        gate=json.loads((folder/'release_precheck.json').read_text())
        info[key]={'software_status':stat['status'],'scientific_status':gate['status'],'scientific_approved':gate['approved'],'failed_gates':gate['failed_gates'],'missing_evidence':gate['missing_evidence'],'runs':int(r.shape[0]),'study_runs':len(study),'proteins':int(r.shape[1]),'observed_all_runs':int(obs.sum()),'imputed_study_cells':count}
        matrices[key]=(v,o)
    check('same raw input hashes',hashes['norm']==hashes['joint']==hashes['imp'])
    for label,a,b in zip(['normalized_observed','technical_offsets'],matrices['joint'],matrices['imp']):check('joint vs imputation exact '+label,np.array_equal(a,b,equal_nan=True))
    delta=matrices['joint'][1]-matrices['norm'][1]
    return {'software_verification':'PASS','scientific_certification':'NOT ESTABLISHED','profile':profile,'input_sha256':hashes['norm'],'modes':info,'joint_vs_normalization_offset_rms_log2':float(np.sqrt(np.mean(delta**2))),'joint_imputation_exact_equal':True}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',choices=['auto','routine-qc','full-calibration','covariate-gmf'],default='auto');p.add_argument('--self-test-fixture',action='store_true');p.add_argument('--routine-joint-update',choices=['guarded','fixed','legacy-qc','hybrid','help-guided','fingerprint'],default='guarded');a=p.parse_args();out=a.output.resolve();source=a.input.resolve()
    if a.profile=='auto':a.profile='covariate-gmf' if json.loads((source/'input_settings.json').read_text(encoding='utf-8-sig')).get('help_file','not declared') is None else 'routine-qc'
    if out==source or out in source.parents or source in out.parents:raise ValueError('Use an output directory separate from input')
    out.mkdir(parents=True,exist_ok=False);roots={k:out/k for k in MODES};start=time.monotonic();record={}
    try:
        for key,mode in MODES.items():
            cmd=[sys.executable,str(ROOT/'run_pacs.py'),'--input',str(source),'--output',str(roots[key]),'--profile',a.profile,'--mode',mode,'--routine-joint-update',a.routine_joint_update]
            if a.self_test_fixture:cmd+=['--self-test-fixture']
            print('Running '+mode,flush=True)
            with (out/(key+'.log')).open('w',encoding='utf-8') as f:res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            record[key]=res.returncode;check(mode+' exit 0',res.returncode==0)
        result=verify(roots,a.profile);result['exit_codes']=record;result['elapsed_seconds']=time.monotonic()-start;result['synthetic_fixture']=a.self_test_fixture
    except Exception as e:
        result={'software_verification':'FAIL','scientific_certification':'NOT ESTABLISHED','exit_codes':record,'error':str(e),'elapsed_seconds':time.monotonic()-start};(out/'deployment_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));raise
    (out/'deployment_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
