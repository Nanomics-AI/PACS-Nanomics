"""Diagnose why PACS output resembles raw/T0; does not refit or alter results."""
from pathlib import Path
import argparse,json,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
from io_safe import read_indexed
from study_material_diagnostics import write as repeat_diagnostics

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();r=a.run;p=r/'primary';out=a.output;out.mkdir(parents=True,exist_ok=False)
    y=read_indexed(r/'Prepared_Inputs/protein.csv');m=read_indexed(r/'Prepared_Inputs/metadata.csv');t=read_indexed(p/'technical_offsets.csv');norm=read_indexed(p/'normalized_observed.csv')
    for q in (t,norm):
        if not (q.index.equals(y.index) and q.columns.equals(y.columns)):raise ValueError('IDs/order differ')
    if not m.index.equals(y.index):raise ValueError('Metadata IDs/order differ')
    if not np.isfinite(t.to_numpy()).all() or not np.allclose(y-t,norm,rtol=0,atol=1e-9,equal_nan=True):raise ValueError('Offsets or Y-T identity invalid')
    fixed_path=p/'fixed_T0_offsets.csv';fixed=read_indexed(fixed_path) if fixed_path.exists() else t.copy()
    if not (fixed.index.equals(y.index) and fixed.columns.equals(y.columns)):raise ValueError('Fixed offsets IDs/order differ')
    obs=np.isfinite(y.to_numpy());raw=t.to_numpy();delta=(t-fixed).to_numpy();st=m.role.eq('study');rep=m.loc[st].groupby('material_id').size();audit={}
    def safe_rms(v,mask):return float(np.sqrt(np.mean(v[mask]**2))) if mask.any() else None
    for name,fp in [('study_transfer',p/'study_transfer_audit.json'),('repeat_latent',p/'repeat_latent_audit.json'),('hybrid',p/'hybrid/hybrid_repeat_audit.json'),('joint',p/'joint_update_audit.json')]:
        if fp.exists():
            d=json.loads(fp.read_text());audit[name]={k:d.get(k) for k in ['attempted','accepted','reason','selected','outer_score','outer_vs_raw','outer_vs_prior2'] if k in d}
    rows=[]
    for role in m.role.unique():
        mask=obs&m.role.eq(role).to_numpy()[:,None];n=int(mask.sum());rows.append(dict(role=role,observations=n,raw_to_final_rms_log2=safe_rms(raw,mask),fixed_to_final_rms_log2=safe_rms(delta,mask) if fixed_path.exists() else None,raw_changed_fraction=float((np.abs(raw[mask])>1e-9).mean()) if n else None,additional_changed_fraction=float((np.abs(delta[mask])>1e-9).mean()) if n and fixed_path.exists() else None))
    pd.DataFrame(rows).to_csv(out/'effect_by_role.csv',index=False)
    rs=pd.DataFrame({'role':m.role,'material_id':m.material_id,'plate':m.plate,'n_observed':obs.sum(1),'offset_rms_log2':[safe_rms(raw[i],obs[i]) for i in range(len(y))],'additional_offset_rms_log2':[safe_rms(delta[i],obs[i]) for i in range(len(y))]});rs.to_csv(out/'effect_by_sample.csv')
    summary={'runs':len(m),'study_runs':int(st.sum()),'study_materials':len(rep),'singleton_materials':int((rep==1).sum()),'repeated_materials':int((rep>=2).sum()),'cross_plate_repeated_materials':int((m.loc[st].groupby('material_id').plate.nunique()>=2).sum()),'proteins':y.shape[1],'fixed_reference_available':fixed_path.exists(),'stage_audit':audit,'roles':rows,'interpretation':'Zero offsets can mean insufficient support or a rejected candidate, not proof of absence of technical variation. Study repeatability is descriptive unless evaluated in cross-fit.'}
    summary['repeatability']=repeat_diagnostics(y,m,{'Raw':t*0,**({'Fixed T0':fixed} if fixed_path.exists() else {}),'Final':t},out)
    (out/'effect_diagnosis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False));print(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
