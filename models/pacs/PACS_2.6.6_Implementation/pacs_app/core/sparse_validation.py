"""Support-preserving holdouts. Never fill native missing entries for validation."""
import numpy as np

def repair_mask(y, proposed, min_train=1):
    obs=np.isfinite(y); mask=np.asarray(proposed,bool).copy() & obs
    # Preserve min(original count, min_train) observations along BOTH axes.
    for i in np.flatnonzero(mask.any(1)):
        need=min(min_train,int(obs[i].sum()))-int((obs[i]&~mask[i]).sum())
        if need>0: mask[i,np.flatnonzero(mask[i])[:need]]=False
    for j in np.flatnonzero(mask.any(0)):
        need=min(min_train,int(obs[:,j].sum()))-int((obs[:,j]&~mask[:,j]).sum())
        if need>0: mask[np.flatnonzero(mask[:,j])[:need],j]=False
    # A row and column may each have observations but still belong to separate latent blocks.
    if mask.any():mask &= connected_support(obs&~mask)
    train=obs&~mask
    assert not (mask & ~(train.any(0)[None,:]&train.any(1)[:,None])).any()
    return mask

def mask_diagnostics(y,mask,pred=None):
    obs=np.isfinite(y); train=obs&~mask; support=train.any(0)[None,:]&train.any(1)[:,None]; n=int(mask.sum())
    d=dict(observed=int(obs.sum()),masked=n,train_observed=int(train.sum()),empty_train_rows=int((~train.any(1)).sum()),empty_train_proteins=int((~train.any(0)).sum()),unsupported_holdouts=int((mask&~support).sum()),disconnected_holdouts=int((mask&~connected_support(train)).sum()) if mask.any() else 0)
    if pred is not None:
        valid=mask&np.isfinite(pred); d.update(finite_predictions=int(valid.sum()),prediction_coverage=float(valid.sum()/n) if n else None,rmse=float(np.sqrt(np.mean((pred[valid]-y[valid])**2))) if n and valid.sum()==n else np.nan)
    return d

def connected_support(observed):
    """Cells whose sample and protein are linked by observed bipartite edges.
    Disconnected blocks do not establish a common latent coordinate system.
    """
    from scipy.sparse import csr_matrix, bmat
    from scipy.sparse.csgraph import connected_components
    obs=np.asarray(observed,bool); n,p=obs.shape
    a=csr_matrix(obs)
    graph=bmat([[None,a],[a.T,None]],format='csr')
    _,label=connected_components(graph,directed=False)
    return (label[:n,None]==label[None,n:]) & obs.any(1)[:,None] & obs.any(0)[None,:]
