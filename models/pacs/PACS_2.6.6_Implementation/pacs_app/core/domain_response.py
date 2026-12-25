"""Two-domain HELP/plate calibration, identified by matched biological-sample contrasts.
Each observed contrast enters one objective; QC and study coefficients are
regularized toward one another. This is a guarded replacement, never an additive
correction on top of the accepted technical offset.
"""
import numpy as np
from scipy.stats import f as f_dist


def _stats(Y,X,groups,j):
    d=X.shape[1];G=np.zeros((d,d));b=np.zeros(d);ss=0.;df=0
    for g in groups:
        ix=g[np.isfinite(Y[g,j])]
        if len(ix)<2:continue
        a=X[ix]-X[ix].mean(0);v=Y[ix,j]-Y[ix,j].mean();G+=a.T@a;b+=a.T@v;ss+=v@v;df+=len(ix)-1
    return G,b,ss,df


def domain_coefficients(Y,X,qc,study,shrink=4.,ridge=2.):
    """One penalized contrast objective, QC response and study response.
    Joint screening of the study block controls unsupported proteins; QC prior
    cannot by itself enable subtraction for a protein without study evidence.
    """
    from unified_gmf import _bh
    Y=np.asarray(Y,float);X=np.asarray(X,float);d=X.shape[1];p=Y.shape[1]
    out=np.zeros((d,p));qout=np.zeros_like(out);pv=np.ones(p)
    if not d or len(study)<3 or not qc:return qout,out,np.zeros(p,bool)
    I=np.eye(d)
    for j in range(p):
        Q,q,_,nq=_stats(Y,X,qc,j);S,s,ss,ns=_stats(Y,X,study,j)
        rank=np.linalg.matrix_rank(S,tol=1e-8)
        if rank!=d or ns<=d or nq<1:continue
        ols=np.linalg.solve(S,s);rss=max(0.,ss-2*s@ols+ols@S@ols)
        pv[j]=f_dist.sf(max(ss-rss,0.)/d/max(rss/(ns-d),1e-12),d,ns-d)
        # QC and Study can have different response; ridge guarantees finite fit.
        K=np.block([[Q+(ridge+shrink)*I,-shrink*I],[-shrink*I,S+(ridge+shrink)*I]])
        z=np.linalg.solve(K,np.r_[q,s]);qout[:,j]=z[:d];out[:,j]=z[d:]
    keep=_bh(pv)<=.10;out[:,~keep]=0.;qout[:,~keep]=0.
    return qout,out,keep
