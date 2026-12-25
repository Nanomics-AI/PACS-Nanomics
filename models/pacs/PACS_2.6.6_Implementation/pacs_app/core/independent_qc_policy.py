"""Conservative independent QC calibration selection, optional.
Only replaces QC rows, with raw and existing fixed calibration as comparators.
No study abundance, outcome labels, or cross-QC-type pooling.
Same-type QC per plate >=3 permits nested same-plate holdout; two permits
only a single prespecified candidate screen, not nested tuning. LM-QC with
one per plate permits HELP-only unseen-plate transfer (no plate estimates).
"""
import numpy as np
from qc_crossfit_pair_audit import heldout_pairs

# Prespecified development grid; these are not independent external test data.
GRID=[('raw','No correction',8.,None,False),('help32','HELP multidimensional',32.,None,False),('help64','HELP multidimensional',64.,None,False),('joint32','HELP + plate',32.,None,False),('joint64','HELP + plate',64.,None,False),('split8_64','HELP + plate',8.,64.,False),('split32_64','HELP + plate',32.,64.,False),('noise32_64','HELP + plate',32.,64.,True)]

def independent_qc_policy(y,h,m,qc,family,baseline,final,fit_response):
    qc=np.asarray(qc,bool);old=np.asarray(final,float);base=np.asarray(baseline,float);Y=y.to_numpy(float)
    audit={'attempted':True,'accepted':False,'baseline_family':family,'scope':'QC-only; fully held-out same-material pair validation, internal development; Study unchanged','materials':{},'reason':'not assessed'};rows=[]
    if not np.array_equal(old[qc],base[qc]):
        audit['reason']='Previously accepted QC refinement retained';return old.copy(),audit,rows
    out=old.copy()
    for mat,g in m.loc[qc].groupby('material_id',sort=True):
        ix=m.index.get_indexer(g.index);by=[m.index.get_indexer(v.index) for _,v in g.groupby('plate',sort=True)]
        record={'accepted':False,'n_runs':len(ix),'n_plates':len(by)};audit['materials'][str(mat)]=record
        # Existing base can have been fit jointly across multiple confirmed QC materials.
        # Cannot evaluate that same policy by silently fitting to just one material.
        if m.loc[qc,'material_id'].nunique()!=1:
            record['reason']='Separate QC materials required; do not pool or replace joint baseline';continue
        if len(by)<3 or len(ix)<6:
            record['reason']='Insufficient independent plates or runs';continue
        min_rep=min(map(len,by));unseen=min_rep==1
        grid=[c for c in GRID if not unseen or c[1]!='HELP + plate']
        def splits(pool):
            blocks=[np.intersect1d(b,pool) for b in by];blocks=[b for b in blocks if len(b)]
            if len(blocks)<3:return []
            if unseen:
                if len(blocks)<6:return []
                k=min(4,len(blocks)//2);return [np.concatenate(blocks[j::k]) for j in range(k)]
            n=min(5,min(map(len,blocks)))
            return [np.array([b[j] for b in blocks]) for j in range(n)] if n>=2 else []
        def pred(pool,c):
            train=np.zeros(len(m),bool);train[pool]=True
            if c is None:return fit_response(y,h,m,train,family)
            _,name,r,pr,nw=c
            if name=='No correction':return np.zeros_like(Y),np.zeros(len(m),bool)
            return fit_response(y,h,m,train,name,ridge=r,plate_ridge=pr,noise_weighted=nw,allow_unseen_help=unseen and name!='HELP + plate')
        def eval_cfg(pool,te,c,model,fold):
            a,fl=pred(pool,c);test=np.zeros(len(m),bool);test[te]=True
            return heldout_pairs(Y-a,m,test,fold,model,fl)
        def score(rr,k,refs=('raw','baseline')):
            keys={(r['fold'],r['material_id'],r['scope']) for r in rr if r['model']==k}
            cand={ (r['fold'],r['material_id'],r['scope']):r for r in rr if r['model']==k}
            if len(keys)<2 or any(cand[x]['n']<30 for x in keys):return None
            ratios=[]
            for ref in refs:
                b={(r['fold'],r['material_id'],r['scope']):r for r in rr if r['model']==ref}
                if b.keys()!=keys or any(b[x]['n']!=cand[x]['n'] for x in keys):return None
                a=np.array([cand[x]['rmse'] for x in sorted(keys)]);v=np.array([b[x]['rmse'] for x in sorted(keys)])
                ratio=np.divide(a,v,out=np.where(a<=1e-12,1.,np.inf),where=v>1e-12)
                if not np.isfinite(ratio).all() or ratio.mean()>=.99 or ratio.max()>1.02:return None
                ratios.append(float(ratio.mean()))
            return ratios[-1]
        def tune(pool):
            rr=[]
            for f,te in enumerate(splits(pool)):
                tr=np.setdiff1d(pool,te)
                if len(tr)<3:continue
                rr+=eval_cfg(tr,te,None,'baseline',f)
                for c in grid:rr+=eval_cfg(tr,te,c,c[0],f)
            good=[(v,c) for c in grid if c[0]!='raw' and (v:=score(rr,c[0])) is not None]
            return min(good,key=lambda x:x[0])[1] if good else None
        outer=splits(ix)
        if len(outer)<2:
            record['reason']='Insufficient independent held-out pairs';continue
        nested=all(len(splits(np.setdiff1d(ix,te)))>=2 for te in outer)
        # With two QC per plate, no inner same-plate holdout exists. Fixed
        # ridge-64 candidate (development prior), no search over outer folds.
        fixed=next(c for c in grid if c[0]==('help64' if unseen else 'joint64'))
        rr=[];choices=[]
        for f,te in enumerate(outer):
            tr=np.setdiff1d(ix,te);c=tune(tr) if nested else fixed;choices.append('baseline' if c is None else c[0]);
            rr+=eval_cfg(tr,te,None,'baseline',f)+eval_cfg(tr,te,GRID[0],'raw',f)+eval_cfg(tr,te,c,'selected',f)
        rows+=rr;record.update(nested=nested,outer_choices=choices,outer_ratio_vs_baseline=score(rr,'selected'))
        if record['outer_ratio_vs_baseline'] is None:
            record['reason']='No stable independent improvement over raw and baseline';continue
        c=tune(ix) if nested else fixed
        if c is None:record['reason']='Full-training tuning selected baseline';continue
        a,fl=pred(ix,c)
        if not np.isfinite(a[ix]).all():record['reason']='Nonfinite candidate';continue
        out[ix]=a[ix];record.update(accepted=True,selected=c[0],reason='Internal QC gate passed; no Study transfer claim');audit['accepted']=True
    audit['reason']='QC-only update accepted' if audit['accepted'] else 'No QC-only candidate accepted; original retained'
    return out,audit,rows
