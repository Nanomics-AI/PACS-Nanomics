"""Matrix-conditioned residual response, fitted only on repeated calibration materials.
Matrix marker must be independently measured, not a phenotype or endogenous abundance.
No attempt to identify an unobserved donor-specific change in technical slopes.
"""
import numpy as np, pandas as pd
from copy import deepcopy
from calibration import fitted, pair_rows, fit_technical
from residual_help import ResidualHELP
from help_response import within

class MatrixResponse:
    def __init__(self,base,penalty=16.,interaction=True):
        self.base=deepcopy(base);self.penalty=penalty;self.interaction=interaction
    def features(self,h,m,fit=False):
        b=self.base.base
        a=h[b.help_cols].to_numpy(float)-m.spike_log2.to_numpy(float)[:,None]-b.href
        u=b._help(h[b.help_cols],m.spike_log2)
        e=a-u[:,:1]-u[:,1:]@b.axes
        if fit:
            self.es=np.maximum(1.4826*np.nanmedian(np.abs(within(e,m.material_id.to_numpy())),axis=0),.08)
            self.ec=np.nanmedian(e,0)
            self.uc=np.median(u,0)
            q=m.matrix_marker.to_numpy(float);self.qc=np.median(q);self.qs=max(np.std(q),.1);self.qlo=q.min();self.qhi=q.max()
        e=np.nan_to_num(np.clip((e-self.ec)/self.es,-4,4));u=(u-self.uc)/b.scale
        q=m.matrix_marker.to_numpy(float)
        # Only interactions with actual measured response. A standalone donor effect is not identifiable.
        x=np.c_[e, ((q-self.qc)/self.qs)[:,None]*np.c_[u,e]] if self.interaction else e
        return x
    def fit(self,y,h,m):
        ca=m.role.eq('calibration');mm=m.loc[ca];self.base.bridge={};x=self.features(h.loc[ca],mm,True);self.anchor=x.mean(0);v=(y.loc[ca]-self.base.offset(y.loc[ca],h.loc[ca],mm)).to_numpy().T
        n,d=x.shape;f=v.shape[0];G=np.zeros((f,d,d));rhs=np.zeros((f,d));cnt0=np.zeros(f)
        for g in mm.material_id.unique():
            i=np.flatnonzero(mm.material_id.eq(g));a=v[:,i];ok=np.isfinite(a);cnt=ok.sum(1);den=np.maximum(cnt,1);xx=x[i][None,:,:]-np.einsum('fn,nd->fd',ok,x[i])[:,None,:]/den[:,None,None];yy=np.where(ok,a-np.nansum(a,1)[:,None]/den[:,None],0);w=ok*(cnt[:,None]>=2)/den[:,None];G+=np.einsum('fn,fni,fnj->fij',w,xx,xx);rhs+=np.einsum('fn,fni,fn->fi',w,xx,yy);cnt0+=cnt*(cnt>=2)
        fac=n/mm.material_id.nunique();P=np.eye(d)*self.penalty;G*=fac;rhs*=fac;first=np.linalg.solve(G+P,rhs[...,None])[...,0];eligible=cnt0>=8;prior=np.median(first[eligible],axis=0);self.coef=np.linalg.solve(G+P,(rhs+self.penalty*prior)[...,None])[...,0].T;self.coef[:,~eligible]=0;self.bridge={};return self
    def support(self,m):
        q=m.matrix_marker.to_numpy(float);return np.isfinite(q)&(q>=self.qlo)&(q<=self.qhi) if self.interaction else np.ones(len(q),bool)
    def offset(self,y,h,m):
        # Do not extrapolate unvalidated matrix interactions; retain standard response and flag.
        mm=m.copy();ok=self.support(mm);mm.loc[~ok,'matrix_marker']=self.qc
        a=(self.features(h,mm)-self.anchor)@self.coef;a[~ok]=0
        out=self.base.offset(y,h,m)+a
        for p,b in self.bridge.items():out.loc[m.plate.eq(p)]+=b
        return out
    def calibrate_bridge(self,y,h,m,shrink=3):
        return ResidualHELP.calibrate_bridge(self,y,h,m,shrink)

def fit177(y,h,m,base=None):
    base=fit_technical(y,h,m) if base is None else base
    robust=bool(base['v170_weight']);cfg=base['v170_config'] if robust else base['v165_config'];q0=base['b' if robust else 'a']
    ca=m.role.eq('calibration');groups=np.array(sorted(m.loc[ca,'material_id'].unique()));rows=[]
    if 'matrix_marker' not in m or not np.isfinite(m.loc[ca,'matrix_marker'].to_numpy(float)).all():return dict(model=q0,selected='SourceRobust (no independent marker)',cv=pd.DataFrame(),selection=pd.DataFrame(),base=base)
    configs=[('residual4',4,False),('residual16',16,False),('interaction4',4,True),('interaction16',16,True),('interaction64',64,True)]
    # Interleave marker-sorted materials to keep each fold representative; never use study/evaluation intensities.
    groups=m.loc[ca].groupby('material_id').matrix_marker.mean().sort_values().index.to_numpy()
    for fold in range(4):
        gs=groups[fold::4];mm=m.loc[ca].copy();mm.loc[mm.material_id.isin(gs),'role']='evaluation';a=y.loc[mm.index];hh=h.loc[mm.index];b=fitted(cfg,a,hh,mm,robust)
        mods={'SourceRobust':b};mods.update({name:MatrixResponse(b,p,inter).fit(a,hh,mm) for name,p,inter in configs})
        for name,mod in mods.items():
            # Evaluate extrapolation fallback as deployed, not a privileged oracle.
            for g,scope,e in pair_rows(a-mod.offset(a,hh,mm),mm):rows.append((fold,g,scope,name,e))
    cv=pd.DataFrame(rows,columns=['fold','material','scope','model','rmse']);wide=cv.pivot(index=['fold','material','scope'],columns='model',values='rmse').dropna();ratio=wide.div(wide.SourceRobust.clip(lower=1e-8),axis=0);s=[]
    for name in ratio:
        v=ratio[name];sc=v.groupby(level='scope').mean();worst=v.groupby(level='material').mean().max();s.append((name,sc['within'],sc['cross'],worst,sc.mean()+.25*worst))
    ss=pd.DataFrame(s,columns=['model','within_ratio','cross_ratio','worst_material_ratio','objective']);ok=ss[(ss.model!='SourceRobust')&(ss.within_ratio<.99)&(ss.cross_ratio<.99)&(ss.worst_material_ratio<1.05)&(ss.objective<1.23)];win=ok.sort_values('objective').iloc[0].model if len(ok) else 'SourceRobust';mod=q0
    if win!='SourceRobust':
        _,p,inter=next(c for c in configs if c[0]==win);mod=MatrixResponse(q0,p,inter).fit(y,h,m).calibrate_bridge(y,h,m)
    return dict(model=mod,selected=win,cv=cv,selection=ss,base=base)

def donor_pair_scores(y,m,t,ids):
    """One max absolute corrected pair difference per donor, feature and scope.
    Only observed matched values; a conservative donor-block score, not absolute-offset uncertainty."""
    z=y-t;res=[]
    for g in ids:
        ix=m.index[m.material_id.eq(g)];ix=ix[~m.loc[ix,'role'].isin(['bridge','study'])];p=m.loc[ix,'plate'].to_numpy();a=z.loc[ix].to_numpy();i,j=np.triu_indices(len(a),1)
        for scope,mask in [('within',p[i]==p[j]),('cross',p[i]!=p[j])]:
            d=np.abs(a[i[mask]]-a[j[mask]]);cnt=np.isfinite(d).sum(0)
            mx=np.max(np.where(np.isfinite(d),d,-np.inf),axis=0) if len(d) else np.full(a.shape[1],-np.inf)
            mx[cnt==0]=np.nan;res.append((str(g),scope,mx))
    return res

def pair_intervals(y,m,t,cal_ids,alpha=.1):
    """Split-conformal upper bounds for observed pair errors, by protein/scope.
    Valid marginally over exchangeable independent donor blocks with same measurement design;
    if there are too few finite donors, output NaN (not a fake interval)."""
    scores=donor_pair_scores(y,m,t,cal_ids);out=[]
    for scope in ['within','cross']:
        a=np.array([v for g,s,v in scores if s==scope]);n=np.isfinite(a).sum(0);k=np.ceil((n+1)*(1-alpha)).astype(int);a=np.sort(np.where(np.isfinite(a),a,np.inf),axis=0);q=a[np.minimum(k-1,len(a)-1),np.arange(a.shape[1])];q[(k>n)|~np.isfinite(q)]=np.nan
        out.append(pd.DataFrame({'protein':y.columns,'scope':scope,'n_donors':n,'halfwidth_log2':q}))
    return pd.concat(out,ignore_index=True)

def sentinel_select(y,m,offsets,sentinel_ids,baseline='SourceRobust',min_donors=5):
    """Independent target-domain repeats used for deployment selection, never final testing.
    Both scopes must improve. Reject if worst mean donor ratio exceeds 1.05.
    No disease labels, study intensity or final-test data are accessed."""
    if len(set(sentinel_ids))<min_donors: return baseline,pd.DataFrame()
    # Sentinel IDs may not overlap calibration, bridge, study, or final evaluation.
    ids=set(map(str,sentinel_ids));used=set(m.loc[~m.role.eq('unused'),'material_id'].astype(str))
    if ids&used:raise ValueError('Sentinel must be an independent unused donor set')
    mm=m.copy();mm.loc[mm.role.eq('evaluation'),'role']='unused';mm.loc[mm.material_id.isin(ids),'role']='evaluation';rows=[]
    for name,off in offsets.items():
        for g,scope,e in pair_rows(y-off,mm):rows.append((g,scope,name,e))
    cv=pd.DataFrame(rows,columns=['donor','scope','model','rmse']);w=cv.pivot(index=['donor','scope'],columns='model',values='rmse').dropna();s=[]
    if len(w)==0 or set(w.index.get_level_values('scope'))!={'within','cross'}:return baseline,cv
    for name in w:
        a=w[name]/w[baseline].clip(lower=1e-9);a=a.mask((w[name]<=1e-9)&(w[baseline]<=1e-9),1.);sc=a.groupby(level='scope').mean();worst=a.groupby(level='donor').mean().max();s.append((name,sc['within'],sc['cross'],worst,sc.mean()+.25*worst,int(a.groupby(level='scope').size().min())))
    s=pd.DataFrame(s,columns=['model','within_ratio','cross_ratio','worst_donor_ratio','objective','n_donors_min']);ok=s[(s.model!=baseline)&(s.n_donors_min>=min_donors)&(s.within_ratio<.98)&(s.cross_ratio<.98)&(s.worst_donor_ratio<=1.05)];win=ok.sort_values('objective').iloc[0].model if len(ok) else baseline
    return win,s
