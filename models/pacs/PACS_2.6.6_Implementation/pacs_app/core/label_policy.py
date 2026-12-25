"""Outcome labels are never abundance predictors in preprocessing."""
import re

def check_technical(tech,protected):
    bad=set(tech)&set(protected)
    bad|={k for k in tech if re.search(r'disease|diagnos|outcome|phenotyp|biological|case.?control|patient.?group|clinical.?group|response.?group|survival|mortality',k,re.I)}
    if bad:raise ValueError('Outcome/protected fields cannot be technical covariates: '+str(sorted(bad)))

def protection_veto(m,tech,protected,numeric=()):
    if not tech or not protected:return False
    from covariate_gmf import design
    # Metadata only: no disease labels enter the predictor. In unanchored data,
    # a declared biological block can veto non-identifiable technical removal.
    if any(k not in m for k in protected):raise ValueError('Unknown protected metadata field')
    mm=m.copy()
    if 'role' in mm and mm.role.nunique()>1:return False
    for k in protected:
        if mm[k].isna().any() or mm[k].astype(str).str.strip().eq('').any():return True
    _,_,a=design(mm,list(tech),list(protected),[k for k in numeric if k in tech or k in protected])
    return not a['technical_identified']
