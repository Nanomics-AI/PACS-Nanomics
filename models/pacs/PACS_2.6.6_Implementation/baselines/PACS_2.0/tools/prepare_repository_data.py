"""Convert local PACS-97-HELPs raw tables to PACS input. No role/scale guessing.
Read test_data_sam/README.md in the repository before choosing material mappings.
"""
import argparse,json,hashlib,re,csv
from pathlib import Path
import pandas as pd,numpy as np

def read(path,sheet=None):
    if path.suffix.lower()=='.xlsx':return pd.read_excel(path,sheet_name=sheet if sheet is not None else 0,dtype=str,keep_default_na=False)
    return pd.read_csv(path,sep='\t' if path.suffix.lower() in ('.tsv','.txt') else ',',dtype=str,keep_default_na=False)
def clean(v):return re.sub(r'\.raw$','',str(v).strip().replace('\\','/').split('/')[-1],flags=re.I)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_unique(x,label):
    if x.duplicated().any() or x.eq('').any():raise ValueError('Duplicate/blank '+label)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['protein','help-report','metadata','role-map','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--metadata-sheet',default=None);p.add_argument('--help-sheet',default='Peptide_Long');p.add_argument('--sample-id-column',default='sample_id');p.add_argument('--plate-column',default='Plate');p.add_argument('--group-column',default='group');p.add_argument('--condition-column',default='condition');p.add_argument('--protein-id-column',default='Protein.Group');p.add_argument('--protein-scale',choices=['linear','log2'],required=True);p.add_argument('--help-spike-mode',choices=['fixed','variable'],required=True);p.add_argument('--spike-column',default='spike_log2');p.add_argument('--exclude-protein-ids',type=Path);p.add_argument('--min-scan-points',type=int,default=8);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    if a.min_scan_points not in (7,8):raise ValueError('Use documented threshold 7 or 8, record sensitivity choice.')
    mp=json.loads(a.role_map.read_text(encoding='utf-8-sig'));m=read(a.metadata,a.metadata_sheet);m.columns=m.columns.str.strip();req=[a.sample_id_column,a.plate_column,a.group_column]
    if not set(req)<=set(m):raise ValueError(f'Metadata missing {set(req)-set(m)}; specify exact column names.')
    m['run_id']=m[a.sample_id_column].map(clean);check_unique(m.run_id,'metadata run IDs');m['group_label']=m[a.group_column].str.strip();unknown=set(m.group_label)-set(mp)
    if unknown:raise ValueError(f'Explicit role-map entry required for every group: {sorted(unknown)}')
    rows=[]
    for _,r in m.iterrows():
        v=mp[r.group_label];role=v['role']
        if role=='exclude':continue
        if role not in ('study','calibration','evaluation'):raise ValueError('Invalid role: '+role)
        mat=r.run_id if role=='study' and 'material_column' not in v else (str(r[v['material_column']]).strip() if 'material_column' in v else v.get('material_id',''))
        if not mat or str(mat).startswith('REPLACE_WITH'):raise ValueError('Explicit repeated-material identity required for '+r.group_label)
        if not str(r[a.plate_column]).strip():raise ValueError('Missing plate '+r.run_id)
        z=dict(run_id=r.run_id,role=role,material_id=mat,plate=str(r[a.plate_column]).strip(),biological_group=str(r.get(a.condition_column,'')),original_group=r.group_label)
        if a.help_spike_mode=='variable':
            if a.spike_column not in m or str(r[a.spike_column]).strip()=='':raise ValueError('Variable HELP requires actual per-run spike log2 amount/reference')
            z['spike_log2']=float(r[a.spike_column]);
        rows.append(z)
    mm=pd.DataFrame(rows);ids=mm.run_id.tolist();prot=read(a.protein);check_unique(prot[a.protein_id_column],'protein IDs');prot=prot.set_index(a.protein_id_column)
    rename={k:clean(k) for k in prot.columns if clean(k) in ids}
    if len(set(rename.values()))!=len(rename):raise ValueError('Protein sample name collision')
    if set(ids)-set(rename.values()):raise ValueError('Unmatched protein samples: '+str(sorted(set(ids)-set(rename.values()))))
    prot=prot[list(rename)].rename(columns=rename).loc[:,ids];prot=prot.replace(['','NA','NaN','nan','N/A','null'],np.nan).apply(pd.to_numeric,errors='raise')
    if np.isinf(prot.to_numpy()).any():raise ValueError('Infinite protein intensity')
    if a.protein_scale=='linear':prot=prot.where(prot>0)
    removed=[]
    if a.exclude_protein_ids:
        removed=[x.strip() for x in a.exclude_protein_ids.read_text().splitlines() if x.strip()];prot=prot.drop(index=removed,errors='raise')
    h=read(a.help_report,a.help_sheet);target='Peptide_Key' if 'Peptide_Key' in h else 'Peptide';required=['Sample',target,'Accurate_AUC','Peak_Detection_QC_Flag','Peak_Scan_Points','N_Common_Transitions'];
    if not set(required)<=set(h):raise ValueError('HELP report missing required fields: '+str(set(required)-set(h)))
    h['run_id']=h.Sample.map(clean);h=h[h.run_id.isin(ids)].copy();h['auc']=pd.to_numeric(h.Accurate_AUC,errors='coerce');h['scan']=pd.to_numeric(h.Peak_Scan_Points,errors='coerce');h['trans']=pd.to_numeric(h.N_Common_Transitions,errors='coerce');valid=h.Peak_Detection_QC_Flag.str.strip().str.upper().eq('PASS')&h.scan.ge(a.min_scan_points)&h.trans.ge(2)&h.auc.gt(0)&np.isfinite(h.auc)
    q=h.loc[valid].copy();q[target]=q[target].str.strip()
    if q[target].eq('').any() or q.duplicated(['run_id',target]).any():raise ValueError('Blank or duplicate HELP target in run; resolve target identity upstream.')
    wide=q.pivot(index=target,columns='run_id',values='auc').reindex(columns=ids)
    if wide.empty or wide.isna().all(0).any():raise ValueError('No passing HELP measurements for runs: '+str(wide.columns[wide.isna().all(0)].tolist()))
    prot.to_csv(out/'protein.csv',index_label='protein_id');wide.to_csv(out/'help.csv',index_label='help_id');mm.to_csv(out/'metadata.csv',index=False)
    (out/'input_settings.json').write_text(json.dumps(dict(protein_scale=a.protein_scale,help_scale='linear',help_spike_mode=a.help_spike_mode,detection_mode='mar'),indent=2))
    pd.DataFrame({'run_id':ids,'passing_HELP':wide.notna().sum(0).reindex(ids).values,'observed_proteins':prot.notna().sum(0).reindex(ids).values}).to_csv(out/'conversion_support.csv',index=False)
    (out/'conversion_manifest.json').write_text(json.dumps(dict(inputs={k:sha(getattr(a,k)) for k in ['protein','help_report','metadata','role_map']},role_mapping=mp,scan_points=a.min_scan_points,HELP_target=target,removed_explicit_protein_ids=removed,excluded_run_ids=m.loc[~m.run_id.isin(ids),'run_id'].tolist(),protein_scale=a.protein_scale,HELP_spike_mode=a.help_spike_mode,warning='Caller must confirm same-material QC assignments, actual HELP amounts and upstream DIA-NN normalization.'),indent=2,ensure_ascii=False));print('Prepared actual inputs at '+str(out))
if __name__=='__main__':main()
