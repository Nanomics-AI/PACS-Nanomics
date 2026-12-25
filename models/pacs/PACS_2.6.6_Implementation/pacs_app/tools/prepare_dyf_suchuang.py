"""Prepare full local GitHub clone for the existing Anchored PACS CLI.
No network access, no guessed repeated patient IDs, no disease label predictor.
"""
from pathlib import Path
import argparse,hashlib,json,sys,subprocess,tempfile
import pandas as pd
from prepare_repository_data import clean
ROOT=Path(__file__).resolve().parents[1]
DATASETS={
 'dyf':('test_data_sam/DYF_data_full','pg_matrix.tsv','Accurate_Quantification_Report_v4_HELPsTest_filtered.xlsx'),
 'suchuang':('test_data_sam/suchuang_data','Plate1-16_QC_report.pg_matrix.tsv','Accurate_Quantification_Report_v4_苏创.xlsx')}

def find_sheet(path,required,explicit=None):
    with pd.ExcelFile(path) as x:
        if explicit is not None:
            if explicit not in x.sheet_names:raise ValueError(f'{path.name}: unknown sheet {explicit}')
            names=[explicit]
        else:names=x.sheet_names
        good=[s for s in names if set(required)<=set(pd.read_excel(x,sheet_name=s,nrows=0).columns.astype(str).str.strip())]
    if len(good)!=1:raise ValueError(f'{path.name}: exactly one sheet with required columns needed; matches {good}. Specify sheet explicitly.')
    return good[0]

def plate_id(v):
    try:
        a=float(v)
        if a.is_integer() and a>0:return str(int(a))
    except (ValueError,TypeError):pass
    raise ValueError(f'Invalid plate: {v!r}')

def prepare_map(m,dataset,reference):
    m=m.copy();m.columns=m.columns.astype(str).str.strip()
    required={'sample_id','plate','group','condition'}
    if not required<=set(m):raise ValueError(f'Missing metadata columns: {required-set(m)}')
    m['sample_id']=m.sample_id.map(clean);m['group']=m.group.str.strip();m['plate']=m.plate.map(plate_id)
    if m.sample_id.eq('').any() or m.sample_id.duplicated().any():raise ValueError('Blank/duplicate metadata run IDs')
    if dataset=='dyf':
        verified=pd.read_csv(ROOT/'templates/dyf_verified_material_map.csv',dtype=str,keep_default_na=False).set_index('run_id')
        selected=m[m.group.isin(['QC','sample'])].copy()
        if set(selected.sample_id)!=set(verified.index):raise ValueError('DYF run IDs differ from verified 69-run mapping. Do not assume technical repeats; supply explicit mapping to generic converter.')
        q=verified.loc[selected.sample_id]
        if list(selected.plate)!=list(q.plate) or list(selected.group.map({'QC':'calibration','sample':'study'}))!=list(q.role):raise ValueError('DYF source plates/roles differ from verified mapping')
        lookup=verified.material_id.to_dict();m['original_biological_sample']=m.sample_id.map(lookup).fillna('')
        mapping={k:{'role':'exclude'} for k in m.group.unique()};mapping.update({'QC':{'role':'calibration','material_column':'original_biological_sample'},'sample':{'role':'study','material_column':'original_biological_sample'}})
    else:
        counts=m.group.value_counts().to_dict()
        if counts!={'QC':32,'Internal-QC':32,'sample':32,'LM-QC':16,'Blank':15}:raise ValueError(f'Suchuang source group counts changed: {counts}; supply verified mapping to generic converter.')
        if m.plate.nunique()!=16:raise ValueError('Expected 16 Suchuang plates')
        m['original_biological_sample']=m.sample_id
        m.loc[m.group.eq(reference),'original_biological_sample']='SUCHUANG_'+reference+'_POOL'
        mapping={k:{'role':'exclude'} for k in counts};mapping[reference]={'role':'calibration','material_column':'original_biological_sample'};mapping['sample']={'role':'study','material_column':'original_biological_sample'}
    return m,mapping

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--qc-reference',choices=['QC','LM-QC'],default='QC');p.add_argument('--output',type=Path,required=True);p.add_argument('--protein-scale',choices=['linear','log2'],required=True);p.add_argument('--help-spike-mode',choices=['fixed'],required=True);p.add_argument('--metadata-sheet');p.add_argument('--help-sheet');p.add_argument('--exclude-protein-ids',type=Path);p.add_argument('--mode',choices=['prepare-only','normalization-only','joint-normalization','joint-imputation'],default='prepare-only');p.add_argument('--analysis-output',type=Path);a=p.parse_args()
    if a.dataset=='dyf' and a.qc_reference!='QC':p.error('DYF has no LM-QC reference')
    if a.mode!='prepare-only' and a.analysis_output is None:p.error('--analysis-output required for analysis')
    relative,protein,help_report=DATASETS[a.dataset];src=a.repo.resolve()/relative;prot=src/protein;helpf=src/help_report;meta=src/'metadata.xlsx'
    for f in (prot,helpf,meta):
        if not f.is_file():raise FileNotFoundError(f)
    ms=find_sheet(meta,['sample_id','group','condition','plate'],a.metadata_sheet)
    hs=find_sheet(helpf,['Sample','Peptide_Key','Accurate_AUC','Peak_Detection_QC_Flag','Peak_Scan_Points','N_Common_Transitions'],a.help_sheet)
    m=pd.read_excel(meta,sheet_name=ms,dtype=str,keep_default_na=False);m=m[m.sample_id.str.strip().ne('')].copy();m,mapping=prepare_map(m,a.dataset,a.qc_reference)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d);m.to_csv(tmp/'verified_metadata.csv',index=False);(tmp/'role_map.json').write_text(json.dumps(mapping))
        cmd=[sys.executable,str(ROOT/'tools/prepare_repository_data.py'),'--protein',str(prot),'--help-report',str(helpf),'--metadata',str(tmp/'verified_metadata.csv'),'--role-map',str(tmp/'role_map.json'),'--output',str(a.output.resolve()),'--plate-column','plate','--help-sheet',hs,'--protein-scale',a.protein_scale,'--help-spike-mode',a.help_spike_mode]
        if a.exclude_protein_ids:cmd+=['--exclude-protein-ids',str(a.exclude_protein_ids.resolve())]
        subprocess.run(cmd,check=True)
    def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    pd.DataFrame(m[['sample_id','group','plate','original_biological_sample']]).to_csv(a.output/'source_material_mapping.csv',index=False)
    (a.output/'repository_source_manifest.json').write_text(json.dumps({'dataset':a.dataset,'QC_reference':a.qc_reference,'source_sha256':{str(x.relative_to(a.repo.resolve())):sha(x) for x in (prot,helpf,meta)},'metadata_sheet':ms,'HELP_sheet':hs,'role_mapping':mapping,'verified_DYF_material_map_SHA256':sha(ROOT/'templates/dyf_verified_material_map.csv') if a.dataset=='dyf' else None,'warning':'Confirm fixed spike amount, upstream normalization, and explicit HELP-derived protein exclusion. Suchuang patient repeats are not assumed. QC types kept separate.'},indent=2,ensure_ascii=False))
    if a.mode!='prepare-only':subprocess.run([sys.executable,str(ROOT/'run_pacs.py'),'--input',str(a.output.resolve()),'--mode',a.mode,'--output',str(a.analysis_output.resolve())],check=True)
if __name__=='__main__':main()
