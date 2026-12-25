"""Build PACS detection inputs from independently measured, paired raw-scale references.
No missing reference values are invented. CSV/TSV matrices; explicit run mapping.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
DOMAINS=('source','target','validation')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def matrix(path,orientation,scale):
    path=Path(path); sep='\t' if path.suffix.lower() in ('.tsv','.txt') else ','
    # Preserve exact IDs (including leading zeros); inspect headers before pandas mangles duplicates.
    import csv
    with path.open(encoding='utf-8-sig',newline='') as f:
        head=next(csv.reader(f,delimiter=sep))
    if len(set(head[1:]))!=len(head[1:]): raise ValueError(f'Duplicate feature/run columns: {path}')
    a=pd.read_csv(path,sep=sep,dtype=str,keep_default_na=False); a=a.set_index(a.columns[0])
    a.index=a.index.astype(str); a.columns=a.columns.astype(str)
    if not a.index.is_unique or not a.columns.is_unique or any(not x.strip() for x in [*a.index,*a.columns]): raise ValueError(f'Invalid IDs: {path}')
    if orientation=='protein-by-run': a=a.T
    elif orientation!='run-by-protein': raise ValueError('orientation must be run-by-protein or protein-by-run')
    a=a.replace(['','NA','NaN','nan','N/A','null'],np.nan).apply(pd.to_numeric,errors='raise').astype(float)
    if np.isinf(a.to_numpy()).any(): raise ValueError(f'Infinite values: {path}')
    if scale=='linear':
        if (a<0).any().any(): raise ValueError(f'Negative linear intensity: {path}')
        a=np.log2(a.where(a>0))
    elif scale!='log2': raise ValueError('scale must be linear or log2; zero in log2 is a valid number')
    return a

def prepare(protein,design,out):
    design=Path(design).resolve(); out=Path(out).resolve(); cfg=json.loads(design.read_text())
    if set(cfg)!=set(DOMAINS): raise ValueError('Design must contain exactly source, target, validation')
    # Model protein input is already log2 sample-by-protein.
    features=matrix(protein,'run-by-protein','log2').columns
    if out.exists() and any(out.iterdir()): raise ValueError('Detection output must be empty')
    payload={}; records=[]; seen_runs=set(); seen_ref=set(); seen_donors=set(); seen_materials=set(); filehash=set()
    for domain in DOMAINS:
        z=cfg[domain]; required={'reference','assay','pairs','reference_orientation','assay_orientation','reference_scale','assay_scale','reference_basis','reference_scale_evidence'}
        if set(z)!=required: raise ValueError(f'{domain}: required keys {sorted(required)}')
        if z['reference_basis'] not in ['independent_reference_proxy','known_expected_raw_log2']: raise ValueError('Reference basis must be independent_reference_proxy or known_expected_raw_log2')
        if not isinstance(z['reference_scale_evidence'],str) or not z['reference_scale_evidence'].strip() or z['reference_scale_evidence'].startswith('REPLACE WITH'): raise ValueError('Document independent raw-scale comparability evidence')
        paths={k:(design.parent/z[k]).resolve() for k in ('reference','assay','pairs')}
        hashes={k:sha(p) for k,p in paths.items()}
        if paths['reference']==paths['assay'] or hashes['reference']==hashes['assay']: raise ValueError(f'{domain}: reference cannot be the assay itself')
        if any(hashes[k] in filehash for k in ('reference','assay')): raise ValueError('Do not reuse intensity files across domains; split by donor first')
        filehash.update(hashes[k] for k in ('reference','assay'))
        r=matrix(paths['reference'],z['reference_orientation'],z['reference_scale']); a=matrix(paths['assay'],z['assay_orientation'],z['assay_scale'])
        if not set(features)<=set(r.columns) or not set(features)<=set(a.columns): raise ValueError(f'{domain}: protein IDs missing from input columns; provide the explicit feature universe, blanks for non-detection only')
        p=pd.read_csv(paths['pairs'],dtype=str,keep_default_na=False)
        required_cols={'assay_run_id','reference_run_id','material_id','donor_id','reference_to_assay_log2_offset'}
        if set(p.columns)!=required_cols or (p=='').any().any(): raise ValueError(f'{domain}: pairs must have exactly {sorted(required_cols)} and no blanks')
        if p.duplicated(['assay_run_id','reference_run_id']).any(): raise ValueError('Duplicate pair')
        if len(p.assay_run_id.unique())<9 or p.donor_id.nunique()<3: raise ValueError(f'{domain}: need >=9 paired assay runs and >=3 independent donors')
        if set(p.assay_run_id)!=set(a.index): raise ValueError(f'{domain}: every assay run must be mapped exactly')
        if not set(p.reference_run_id)<=set(r.index): raise ValueError(f'{domain}: mapped reference run missing')
        if set(p.assay_run_id)&set(p.reference_run_id): raise ValueError('Assay and reference IDs must be distinct acquisitions')
        if (p.groupby('assay_run_id')[['material_id','donor_id']].nunique()>1).any().any() or (p.groupby('reference_run_id')[['material_id','donor_id']].nunique()>1).any().any() or (p.groupby('material_id').donor_id.nunique()>1).any(): raise ValueError('Inconsistent material/donor assignment')
        ar=set(p.assay_run_id); rr=set(p.reference_run_id); dd=set(p.donor_id); mm=set(p.material_id)
        if (ar|rr)&(seen_runs|seen_ref) or dd&seen_donors or mm&seen_materials: raise ValueError('Detection domains must have disjoint acquisitions, materials and donors')
        seen_runs|=ar; seen_ref|=rr; seen_donors|=dd; seen_materials|=mm
        p['reference_to_assay_log2_offset']=pd.to_numeric(p.reference_to_assay_log2_offset,errors='raise')
        if not np.isfinite(p.reference_to_assay_log2_offset).all(): raise ValueError('Nonfinite externally supplied offset')
        ids=list(dict.fromkeys(p.assay_run_id)); rows=[]; groups=[]
        for run in ids:
            q=p[p.assay_run_id.eq(run)]; values=r.loc[q.reference_run_id,features].to_numpy()+q.reference_to_assay_log2_offset.to_numpy()[:,None]
            # Median of available independent measurements of same material, after supplied scale transfer.
            rows.append(pd.DataFrame(values).median(axis=0).to_numpy());groups.append(q.donor_id.iloc[0])
        ref=pd.DataFrame(rows,index=ids,columns=features); miss=a.loc[ids,features].isna().astype('uint8')
        if ref.isna().any().any():
            bad=ref.isna().sum(); example=bad[bad>0].head(8).to_dict()
            raise ValueError(f'{domain}: {int(bad.sum())} reference cells unknown; current calibrated engine requires complete reference. Obtain more independent measurements or explicitly restrict common protein universe; never fill with assay/GMF values. Examples {example}')
        if miss.to_numpy().min()==miss.to_numpy().max(): raise ValueError(f'{domain}: both detected and undetected examples required')
        payload[domain]=(ref,miss,p,pd.DataFrame({'donor_id':groups},index=ids))
        records.append(dict(domain=domain,runs=len(ids),donors=len(dd),materials=len(mm),proteins=len(features),missing_fraction=float(miss.to_numpy().mean()),reference_basis=z['reference_basis'],reference_scale_evidence=z['reference_scale_evidence'],reference_aggregation='median of independent same-material log2 measurements after externally supplied offset',input_sha256=hashes,reference_scale=z['reference_scale'],assay_scale=z['assay_scale']))
    out.mkdir(parents=True,exist_ok=True); config={}
    for domain,(r,m,p,g) in payload.items():
        for suffix,df in [('ref',r),('missing',m),('groups',g)]:
            path=out/f'{domain}-{suffix}.csv';df.to_csv(path);config[f'{domain}-{suffix}']=str(path)
        p.to_csv(out/f'{domain}-pairs-audit.csv',index=False)
    manifest={'status':'format and pairing validated, not proof of biological or scale provenance','design_sha256':sha(design),'protein_sha256':sha(protein),'domains':records,'warnings':['Independent measurements are proxies for unknown pre-censoring intensities; detection model may be biased by reference measurement error and selection.','Verify matched biological material, donor identity, bridge scaling, and independence from final evaluation/study runs. No synthetic or GMF-filled references permitted.'],'output_sha256':{k:sha(v) for k,v in config.items()}}
    (out/'detection_input_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False));return config

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protein',required=True,type=Path);p.add_argument('--design',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();print(json.dumps(prepare(a.protein,a.design,a.output),indent=2))
if __name__=='__main__': main()
