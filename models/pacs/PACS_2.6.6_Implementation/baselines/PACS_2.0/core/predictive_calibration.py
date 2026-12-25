"""Predictive calibration from cross-fitted detected measurements. Fixed normalization.
Predictive residual scale includes estimation error; not a biological variance decomposition.
"""
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.optimize import minimize_scalar

def conditional(mean,offset,var,params,detected):
    mean,offset,var=np.asarray(mean),np.asarray(offset),np.asarray(var)
    if params is None:return mean.copy()
    q,c,w=params; s=np.sqrt(var+w*w); z=(c-offset-mean)/s
    logpdf=-z*z/2-.5*np.log(2*np.pi)
    if detected:return mean+np.exp(logpdf-log_ndtr(-z))*var/s
    pm=q+(1-q)*ndtr(z)
    return mean-(1-q)*np.exp(logpdf)*var/s/np.maximum(pm,1e-12)

def calibrate_scale(means,values,offsets,base_var,params,prior=24.):
    """Cross-fitted held-out detected intensity conditional Gaussian likelihood.
    Shrink feature scales to pooled scale; bounds are numerical regularization.
    """
    a,y,t,v=map(np.asarray,(means,values,offsets,base_var)); ok=np.isfinite(a)&np.isfinite(y)&np.isfinite(t)
    base=np.broadcast_to(v,(a.shape[1],)).copy()
    def loss(logscale,cols):
        vv=base[cols]*np.exp(logscale); aa=a[:,cols]; yy=y[:,cols]; tt=t[:,cols]; good=ok[:,cols]
        term=.5*((yy-aa)**2/vv+np.log(vv))
        if params is not None:
            q,c,w=params; c=np.broadcast_to(c,base.shape)[cols];w=np.broadcast_to(w,base.shape)[cols]
            term+=log_ndtr((aa+tt-c)/np.sqrt(vv+w*w))
        return np.sum(term[good])
    lim=(-2.3,2.3); allcols=np.arange(len(base)); pooled=minimize_scalar(lambda z:loss(z,allcols),bounds=lim,method='bounded').x
    out=np.ones_like(base)*pooled; counts=ok.sum(0)
    for j in np.flatnonzero(counts>=5):
        out[j]=minimize_scalar(lambda z:loss(z,[j])+.5*prior*(z-pooled)**2,bounds=lim,method='bounded').x
    return base*np.exp(out),counts,float(np.exp(pooled))

def fit_predictive(y,t,Z,sigma,params,seed=185,rank=4,feature_penalty=8.):
    """Fixed-offset GMF with four-fold out-of-entry predictive calibration.
    Returns legacy and optional candidate predictions. Fails closed on nonconvergence.
    """
    from joint_gmf import ModuleGMF
    y,t=np.asarray(y,float),np.asarray(t,float); nat=~np.isfinite(y)
    if y.shape!=t.shape or not np.isfinite(t).all() or np.isinf(y).any():raise ValueError('Require aligned finite offsets and log2 intensity (NaN missing)')
    rng=np.random.default_rng(seed); folds=rng.integers(0,4,size=y.shape); means=[];values=[];offsets=[]
    for k in range(4):
        mask=~nat&(folds==k); train=y.copy();train[mask]=np.nan
        g=ModuleGMF(rank,feature_penalty,False,False,400).fit(train,t,nat,Z,sigma,params)
        if not g.converged:raise RuntimeError('Crossfit did not converge; retain prior output')
        means.append(np.where(mask&g.support,g.mean(),np.nan));values.append(np.where(mask,y-t,np.nan));offsets.append(t)
    var,count,scale=calibrate_scale(np.concatenate(means),np.concatenate(values),np.concatenate(offsets),np.asarray(sigma)**2,params)
    g=ModuleGMF(rank,feature_penalty,False,False,400).fit(y,t,nat,Z,sigma,params)
    if not g.converged:raise RuntimeError('Final fit did not converge; retain prior output')
    mean=np.where(g.support,g.mean(),np.nan); legacy=g.predict(t,nat);candidate=conditional(mean,t,var,params,False)
    return g,legacy,candidate,var,count,scale
