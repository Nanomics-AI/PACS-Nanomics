"""Research predictor: shared material-level low rank, conditional on accepted offsets.
No observed intensity or technical offset is modified. Native NA is not treated as truth.
Only confirmed same-material repeats; no outcome labels or HELP re-fitting here.
"""
import numpy as np
from sparse_validation import connected_support

CONFIGS=[(r,a,w) for r in (2,4,8) for a in (.5,1.) for w in (0.,.5)]

def aggregate(A,meta):
    A=np.asarray(A,float); groups=[]
    if len(meta)!=len(A) or not meta.index.is_unique or 'material_id' not in meta:raise ValueError('Aligned material metadata required')
    if meta.material_id.isna().any() or meta.material_id.astype(str).str.strip().eq('').any():raise ValueError('Missing material ID')
    for _,g in meta.groupby('material_id',sort=True):
        if 'biological_group' in g and g.biological_group.dropna().nunique()>1:raise ValueError('Conflicting biological group for same material')
        groups.append(meta.index.get_indexer(g.index))
    sh=np.zeros(len(A)); gm=np.zeros(len(A),int); means=[]
    for m,ix in enumerate(groups):
        gm[ix]=m
        for i in ix:
            d=[]
            for j in ix:
                if i==j:continue
                ok=np.isfinite(A[i])&np.isfinite(A[j]);
                if ok.sum()>=20:d.append(np.median(A[i,ok]-A[j,ok]))
            if d:sh[i]=np.mean(d)*(len(ix)-1)/len(ix)
        sh[ix]-=sh[ix].mean()
        z=A[ix]-sh[ix,None];count=np.isfinite(z).sum(0);means.append(np.divide(np.nansum(z,0),count,out=np.full(A.shape[1],np.nan),where=count>0))
    return np.array(means),gm,sh,groups

def em(M,rank,iterations=5):
    M=np.asarray(M,float);obs=np.isfinite(M);cnt=obs.sum(0);mu=np.divide(np.nansum(M,0),cnt,out=np.zeros(M.shape[1]),where=cnt>0);X=np.where(obs,M-mu,0.);k=min(rank,max(0,min(M.shape)-1));Q=np.zeros_like(X)
    for _ in range(iterations):
        if k:
            u,s,v=np.linalg.svd(X,full_matrices=False);Q=(u[:,:k]*(.95*s[:k]))@v[:k]
        X=np.where(obs,M-mu,Q)
    return np.where(connected_support(obs),Q+mu,np.nan)

def candidates(A,offset,meta,base):
    A=np.asarray(A,float);offset=np.asarray(offset,float);base=np.asarray(base,float)
    if A.shape!=offset.shape or A.shape!=base.shape or not np.isfinite(offset).all():raise ValueError('Aligned finite technical offsets required')
    M,gm,sh,groups=aggregate(A-offset,meta)
    if len(groups)<4 or sum(len(g)>1 for g in groups)<3:return {}
    # Only apply to repeated material runs; singleton rows retain original GMF.
    repeated=np.array([len(groups[m])>1 for m in gm])[:,None]
    # Same-material observed proxy for missing cells (includes no target observation).
    rep=M[gm]+sh[:,None]+offset;out={};support=connected_support(np.isfinite(A))
    for r in (2,4,8):
        mat=em(M,r)[gm]+sh[:,None]+offset
        # No new support introduced; existing GMF can abstain.
        ok=repeated&support&np.isfinite(mat)&np.isfinite(base)&~np.isfinite(A)
        for a in (.5,1.):
            b=np.where(ok,(1-a)*base+a*mat,base)
            for w in (0.,.5):
                # Can only access another run's observed value, never recursively impute.
                out[key((r,a,w))]=np.where(ok&np.isfinite(rep),(1-w)*b+w*rep,b) if w else b.copy()
    return out

def key(c):return f'r{c[0]}_a{c[1]:g}_w{c[2]:g}'
def metrics(truth,mask,pred):
    e=np.asarray(pred)[mask]-np.asarray(truth)[mask]
    if not len(e) or not np.isfinite(e).all():return None
    return {'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(np.abs(e))),'n':int(len(e))}

def score(truth,mask,base,choices):
    return {'base':metrics(truth,mask,base),**{k:metrics(truth,mask,v) for k,v in choices.items()}}

def choose(rows):
    ratios={}
    for c in CONFIGS:
        k=key(c);v=[]
        for lab in ('random','low'):
            d=rows.get(lab,{});b=d.get('base');a=d.get(k)
            if b is None or a is None or b['rmse']<=1e-12:break
            v.append(a['rmse']/b['rmse'])
        if len(v)==2:ratios[k]=v
    good=[(np.mean(v),k) for k,v in ratios.items() if max(v)<=1.02 and np.mean(v)<.99]
    return {'selected':min(good)[1] if good else 'base','inner_ratios':ratios}

def outer_gate(rows):
    ratios={}
    for lab in ('random','low'):
        r=rows.get(lab,{});b=r.get('base');a=r.get('candidate')
        if a is not None and b is not None and b['rmse']>1e-12:ratios[lab]=a['rmse']/b['rmse']
    return {'passed':bool(len(ratios)==2 and max(ratios.values())<=1.02 and np.mean(list(ratios.values()))<.99),'ratios':ratios}
