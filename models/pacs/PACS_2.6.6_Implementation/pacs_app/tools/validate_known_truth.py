"""Evaluate known abundance/technical truths against observed cells only.
Inputs must be independent run-by-protein log2 truth tables, not estimated from PACS output.
This tool does not certify provenance. Use synthetic fixture truths only for software QA.
"""
from pathlib import Path
import argparse,json,sys,hashlib
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from io_safe import read_indexed

def read(p):
    return read_indexed(p)

def aligned(a,y):
    if not set(y.index)<=set(a.index) or not set(y.columns)<=set(a.columns):raise ValueError('Truth IDs do not cover requested study matrix')
    return a.loc[y.index,y.columns].astype(float)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--abundance-truth',type=Path,required=True);p.add_argument('--technical-truth',type=Path);p.add_argument('--protein-classes',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--provenance',required=True);a=p.parse_args()
    root=a.run/'primary';meta=read_indexed(a.run/'Prepared_Inputs/metadata.csv');raw=read(a.run/'Prepared_Inputs/protein.csv');ids=meta.index[meta.role.eq('study')];raw=raw.loc[ids];truth=aligned(read(a.abundance_truth),raw);tech=aligned(read(a.technical_truth),raw) if a.technical_truth else None
    cls=read(a.protein_classes).loc[raw.columns,'kind'].astype(str) if a.protein_classes else pd.Series('all',index=raw.columns);obs=raw.notna()&truth.notna();g=meta.loc[ids,'biological_group'] if 'biological_group' in meta else pd.Series('',index=ids);levels=sorted(g.dropna().unique());models={'Raw':raw,'PACS':aligned(read(root/'normalized_observed.csv'),raw)}
    if (root/'fixed_T0_normalized.csv').exists():models['Fixed T0']=aligned(read(root/'fixed_T0_normalized.csv'),raw)
    if (root/'qc_only_candidate_increment.csv').exists() and (root/'fixed_T0_offsets.csv').exists():models['QC residual candidate']=raw-aligned(read(root/'fixed_T0_offsets.csv'),raw)-aligned(read(root/'qc_only_candidate_increment.csv'),raw)
    rows=[]
    def rms(x):
        ar=x.to_numpy(float);ok=np.isfinite(ar);return float(np.sqrt(np.mean(ar[ok]**2))) if ok.any() else None
    import itertools
    for name,x in models.items():
        if not np.isfinite(x.to_numpy()[obs.to_numpy()]).all():raise ValueError('Missing or nonfinite model prediction on matched observed truth: '+name)
        x=x.where(obs);b=truth.where(obs);t=raw-x
        for label in cls.unique():
            k=cls.eq(label);err=(x-b).loc[:,k];fcs=[]
            for l,r in itertools.combinations(levels,2):
                lm=g.eq(l);rm=g.eq(r);support=(b.loc[lm].count()>=3)&(b.loc[rm].count()>=3);d=((x.loc[rm].mean()-x.loc[lm].mean())-(b.loc[rm].mean()-b.loc[lm].mean())).where(support).loc[k];fcs.extend(d.dropna().tolist())
            rows.append(dict(model=name,protein_class=label,matched_observed=int(err.notna().sum().sum()),abundance_rmse_log2=rms(err),fold_change_rmse_log2=float(np.sqrt(np.mean(np.square(fcs)))) if fcs else None,technical_offset_rmse_log2=rms((t-tech).where(obs).loc[:,k]) if tech is not None else None))
    a.output.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output/'known_truth_metrics.csv',index=False);(a.output/'known_truth_provenance.json').write_text(json.dumps({'provenance':a.provenance,'matched_truth_cells':int(obs.sum().sum()),'observed_cells':int(raw.notna().sum().sum()),'truth_sha256':hashlib.sha256(a.abundance_truth.read_bytes()).hexdigest(),'normalized_sha256':hashlib.sha256((root/'normalized_observed.csv').read_bytes()).hexdigest(),'scope':'Observed matched cells; provenance and independent truth must be verified by study owner. No release certification.'},indent=2))
if __name__=='__main__':main()
