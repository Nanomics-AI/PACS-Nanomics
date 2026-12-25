"""Separate missing noisy measurement and biological-abundance predictions.
Independent repeated material residuals estimate effective measurement variance.
Intervals exclude model/parameter uncertainty; no study group labels used.
"""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize

def estimate_measurement_variance(y, offset, metadata, ids, params, prior_df=20.):
    ids=set(map(str,ids)); ix=metadata.material_id.astype(str).isin(ids).to_numpy()
    if not ids or set(metadata.material_id.astype(str)[ix])!=ids:raise ValueError('Missing independent repeat materials')
    if not metadata.loc[ix,'role'].eq('unused').all():raise ValueError('Variance calibration must use unused independent repeated materials')
    groups,gi=np.unique(metadata.material_id.astype(str)[ix],return_inverse=True)
    if (np.bincount(gi)<2).any():raise ValueError('Each variance material needs repeated observations')
    a=np.asarray(y,float)[ix];t=np.asarray(offset,float)[ix];r=a-t;obs=np.isfinite(a);n,p=a.shape;G=len(groups)
    count=np.stack([obs[gi==g].sum(0) for g in range(G)]);sums=np.stack([np.nansum(r[gi==g],0) for g in range(G)])
    support=count>=2; mu=np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
    active=support[gi];o=obs&active;nat=~obs&active;df=np.maximum(count-1,0).sum(0)
    vnum=np.sum(np.where(o,(r-mu[gi])**2,0),0);v=np.divide(vnum,df,out=np.full(p,np.nan),where=df>0);pool=np.nanmedian(v)
    if not np.isfinite(pool) or pool<=0:raise ValueError('Insufficient repeat contrasts')
    v0=(np.nan_to_num(v,nan=pool)*df+prior_df*pool)/(df+prior_df);v0=np.clip(v0,.0025,4.)
    if params is None:return v0,df,True
    q,c,w=params;q=np.broadcast_to(q,(p,));c=np.broadcast_to(c,(p,));w=np.broadcast_to(w,(p,));no=o.sum(0);rr=np.where(o,r,0.)
    def fun(z):
        m=z[:G*p].reshape(G,p);eta=z[G*p:];var=v0*np.exp(eta);e=np.where(o,m[gi]-rr,0.);g=e/var;ll=.5*np.sum(e*g)+.5*np.sum(no*np.log(var));ge=.5*(no-np.sum(e*g,0));sd=np.sqrt(var+w*w);zz=(c-t-m[gi])/sd;prob=np.maximum(q+(1-q)*ndtr(zz),1e-12);pdf=(1-q)*np.exp(-zz*zz/2)/np.sqrt(2*np.pi);ll-=np.log(prob[nat]).sum();g+=np.where(nat,pdf/prob/sd,0);ge+=np.sum(np.where(nat,pdf/prob*zz*var/(2*sd**2),0),0);ll+=.5*prior_df*np.sum(eta+np.exp(-eta)-1);ge+=.5*prior_df*(1-np.exp(-eta));gm=np.zeros_like(m);np.add.at(gm,gi,g);return ll,np.r_[gm.ravel(),ge]
    z=np.r_[mu.ravel(),np.zeros(p)]; opt=minimize(fun,z,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(G*p)+[(-2,2)]*p,options={'maxiter':300,'ftol':1e-9,'gtol':1e-5});
    correction=1+support.sum(0)/(df+prior_df);var=np.clip(v0*np.exp(opt.x[G*p:])*correction,.0025,4.) if opt.success else v0
    return var,df,bool(opt.success)

def split_predict(g,t,natural,measurement_var,df,min_df=8):
    m=g.mean(); pred=g.predict(t,natural);total=np.broadcast_to(np.asarray(g.sigma)**2,(m.shape[1],));v=np.asarray(measurement_var,float);fraction=np.clip(1-v/total,0,1);usable=(np.asarray(df)>=min_df)&np.isfinite(v)
    fraction=np.where(usable,fraction,1.);bio=np.where(g.support,m+(pred-m)*fraction,np.nan)
    meas_sd=g.conditional_sd(t,natural);bio_var=total*fraction*(1-fraction)+fraction**2*meas_sd**2
    # Inconsistent variance estimates are not valid uncertainty estimates.
    sd=np.where(g.support&usable[None,:]&(v<total)[None,:],np.sqrt(np.maximum(bio_var,0)),np.nan)
    return bio,sd,fraction,usable
