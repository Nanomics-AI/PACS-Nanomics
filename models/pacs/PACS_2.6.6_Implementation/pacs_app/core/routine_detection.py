"""Independent source/target/validation detection calibration. No inferred missing truth."""
import json
import numpy as np
from scipy.special import ndtr
from calibration import detection_select
from detection_calibration import shift_fit
from io_safe import read_indexed

def calibrate(c,y,m,out):
    audit={'requested':c.get('detection-mode','mar'),'used':'MAR-only','validation':'not assessed'}
    if audit['requested']=='mar':
        (out/'detection_audit.json').write_text(json.dumps(audit,indent=2));return None,audit
    refs={}; groups={}
    for k in ('source','target','validation'):
        x=read_indexed(c[k+'-ref']);d=read_indexed(c[k+'-missing']);g=read_indexed(c[k+'-groups']);
        if set(x.index)!=set(d.index) or set(x.columns)!=set(y.columns) or set(d.columns)!=set(y.columns):raise ValueError('Independent detection input IDs differ')
        refs[k]=(x.loc[:,y.columns].to_numpy(float),d.loc[x.index,y.columns].to_numpy(bool));groups[k]=g.loc[x.index,'donor_id'].to_numpy()
    par,name,cv=detection_select(*refs['source'],groups=groups['source']);cv.to_csv(out/'detection_cv.csv',index=False)
    a,b=refs['target'];v,miss=refs['validation'];base=(b.sum(0)+1)/(len(b)+2)
    def loss(p):
        p=np.clip(p,1e-12,1-1e-12);return float(-np.mean(np.where(miss,np.log(p),np.log1p(-p))))
    baseline=loss(base);audit.update(source_selection=name,validation_MAR_logloss=baseline,validation_donors=int(len(set(groups['validation']))))
    if par is not None:
        sh=float(shift_fit(par,refs['target']));q,c0,w=par;par=(q,c0+sh,w);score=loss(q+(1-q)*ndtr((c0+sh-v)/w));audit.update(target_shift_log2=sh,validation_mixed_logloss=score)
        if score<.99*baseline:
            audit.update(used='calibrated MAR/MNAR',validation='passed prespecified 1% independent logloss improvement')
        else:par=None;audit['validation']='not passed; MAR fallback'
    else:audit['validation']='source grouped CV selected MAR; no mixed curve'
    (out/'detection_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return par,audit
