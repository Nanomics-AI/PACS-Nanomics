import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
from help_fingerprint import fingerprint

def run(case):
    rng=np.random.default_rng(212);nq=15;nm=18;n=nq+nm*3;p=80;k=12;plates=np.r_[np.repeat(['P1','P2','P3'],5),np.tile(['P1','P2','P3'],nm)];m=pd.DataFrame(dict(role=['calibration']*nq+['study']*(n-nq),plate=plates,material_id=['QC']*nq+list(np.repeat([f'M{i:02d}' for i in range(nm)],3)),biological_group=['QC']*nq+list(np.repeat(['A']*(nm//2)+['B']*(nm//2),3)),spike_log2=0.),index=[f'R{i}' for i in range(n)]);qc=m.role.eq('calibration').to_numpy()
    Q,_=np.linalg.qr(rng.normal(size=(k,6)));a=rng.normal(size=(n,6));a*=np.array([2.,1.5,1.2,.8,.65,.45]);h=22+a@Q.T+rng.normal(0,.02,(n,k));h[qc]=22+rng.normal(0,.03,(nq,k));bio=rng.normal(0,.5,(nm,p));truth=np.r_[np.tile(rng.normal(15,1,p),(nq,1)),15+np.repeat(bio,3,axis=0)];tech=np.zeros((n,p));tech[nq:]=a[nq:,4:6]@rng.normal(0,.9,(2,p));tech[:,:20]=0
    if case=='null':tech*=0
    y=truth+tech+rng.normal(0,.08,(n,p));mask=rng.random(y.shape)<.06;y[mask]=np.nan;Y=pd.DataFrame(y,index=m.index);H=pd.DataFrame(h,index=m.index);base=np.zeros_like(y);out,au=fingerprint(Y,H,m,qc,base,base,ROOT/'QA_2_3'/('fingerprint_'+case),183)
    st=~qc;ok=np.isfinite(y)&st[:,None];error=lambda a:float(np.sqrt(np.mean((y[ok]-a[ok]-truth[ok])**2)));return dict(case=case,accepted=au['accepted'],reason=au['reason'],raw_RMSE=error(base),selected_RMSE=error(out),QC_offsets_max=float(np.max(np.abs(out[qc]))),offtarget_RMS=float(np.sqrt(np.mean(out[st,:20]**2))),outer_vs_fixed=au.get('outer_vs_fixed'))
if __name__=='__main__':
    rows=[run(c) for c in ('higher_help_dimensions','null')];(ROOT/'QA_2_3'/'fingerprint_truth.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
