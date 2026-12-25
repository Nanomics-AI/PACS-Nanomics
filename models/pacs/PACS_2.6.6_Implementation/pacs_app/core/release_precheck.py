"""Fail closed on missing or failing scientific evidence. Never auto-certify a release."""
import json
from pathlib import Path


def assess(manifest):
    r=manifest.get('scientific_review') or {};mode=manifest.get('requested_mode',manifest.get('mode'))
    failures=[];missing=[]
    if manifest.get('completion_status')!='complete':failures.append('Software pipeline not complete')
    if str(manifest.get('data','')).lower().startswith('synthetic'):missing.append('Real-cohort evidence (synthetic fixture)')
    if manifest.get('independent_technical_gate') is False:failures.append('Independent technical improvement gate failed')
    elif manifest.get('independent_technical_gate') is not True:missing.append('Independent technical improvement gate')
    if mode in ('joint-normalization','joint-imputation'):
        g=r.get('adaptive_masked_prediction_gate','not assessed')
        if g=='failed noninferiority':failures.append('Selected predictor outer holdout noninferiority failed')
        elif g!='passed noninferiority (2% tolerance)':missing.append('Selected predictor outer holdout noninferiority')
        d=(r.get('detection_validation') or {})
        if d.get('requested')=='calibrated' and d.get('used')!='calibrated MAR/MNAR':failures.append('Requested calibrated detection did not pass')
    # The present workflow never proves these from routine study data alone.
    missing.extend(['Independent biological recovery / off-target / mixed perturbation evidence reviewed by study owner','External real-cohort and scale validation; frozen-reference transfer review','Human scientific release authorization'])
    return {'status':'BLOCKED_FAILED_GATE' if failures else 'BLOCKED_MISSING_EVIDENCE','failed_gates':failures,'missing_evidence':missing,'approved':False,'note':'Research output only; no automated release or clinical approval. No switching using locked evaluation data.'}


def write(out,manifest):
    a=assess(manifest);Path(out,'release_precheck.json').write_text(json.dumps(a,indent=2),encoding='utf-8');return a
