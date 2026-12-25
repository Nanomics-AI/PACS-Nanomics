"""Residual HELP response estimated from independent same-material technical contrasts."""
import numpy as np,pandas as pd
from calibration import fitted,pair_rows,fit_technical
from help_response import within
from copy import deepcopy
class ResidualHELP:
    def __init__(self,base,penalty=12.,clip=3.): self.base=deepcopy(base);self.penalty=penalty;self.clip=clip
    def features(self,h,m,fit=False):
        b=self.base.base;a=h[b.help_cols].to_numpy(float)-m.spike_log2.to_numpy(float)[:,None]-b.href
        u=b._help(h[b.help_cols],m.spike_log2);e=a-u[:,:1]-u[:,1:]@b.axes
        if fit:
            w=within(e,m.material_id.to_numpy());self.scale=np.maximum(1.4826*np.nanmedian(np.abs(w-np.nanmedian(w,0)),0),.075);self.center=np.nanmedian(e,0)
        return np.nan_to_num(np.clip((e-self.center)/self.scale,-self.clip,self.clip))
    def fit(self,y,h,m):
        ca=m.role.eq('calibration');mm=m.loc[ca];X=self.features(h.loc[ca],mm,True);self.anchor=X.mean(0);self.base.bridge={}
        Y=(y.loc[ca]-self.base.offset(y.loc[ca],h.loc[ca],mm)).to_numpy().T;groups=mm.material_id.to_numpy();F,n=Y.shape;D=X.shape[1];G=np.zeros((F,D,D));rhs=np.zeros((F,D));count=np.zeros(F)
        for g in np.unique(groups):
            i=np.flatnonzero(groups==g);v=Y[:,i];ok=np.isfinite(v);cnt=ok.sum(1);den=np.maximum(cnt,1);xx=X[i][None,:,:]-np.einsum('fn,nd->fd',ok,X[i])[:,None,:]/den[:,None,None];yy=np.where(ok,v-np.nansum(v,1)[:,None]/den[:,None],0);w=ok*(cnt[:,None]>=2)/den[:,None];G+=np.einsum('fn,fni,fnj->fij',w,xx,xx);rhs+=np.einsum('fn,fni,fn->fi',w,xx,yy);count+=cnt*(cnt>=2)
        fac=n/len(np.unique(groups));G*=fac;rhs*=fac;self.coef=np.linalg.solve(G+np.eye(D)*self.penalty,rhs[:,:,None])[:,:,0].T;self.coef[:,count<8]=0;self.bridge={};return self
    def offset(self,y,h,m):
        out=self.base.offset(y,h,m)+(self.features(h,m)-self.anchor)@self.coef
        for p,b in self.bridge.items():out.loc[m.plate.eq(p)]+=b
        return out
    def calibrate_bridge(self,y,h,m,shrink=0):
        self.bridge={};z=y-self.offset(y,h,m);ca=m.role.eq('calibration');ref=z.loc[ca].groupby(m.loc[ca,'material_id']).median()
        for p,q in m[m.role.eq('bridge')].groupby('plate'):
            dif=[z.loc[v.index].median().to_numpy()-ref.loc[g].to_numpy() for g,v in q.groupby('material_id') if g in ref.index]
            if dif:
                a=np.array(dif);n=np.isfinite(a).sum(0);b=np.nanmedian(a,axis=0);prior=np.nanmedian(b);self.bridge[str(p)]=np.where(n>0,(np.nan_to_num(b)*n+shrink*prior)/np.maximum(n+shrink,1),0)
        return self

def fit176(y,h,m,base=None):
    base=fit_technical(y,h,m) if base is None else base;robust=bool(base['v170_weight']);cfg=base['v170_config'] if robust else base['v165_config'];groups=np.array(sorted(m.loc[m.role.eq('calibration'),'material_id'].unique()));rows=[];penalties=[4.,16.,64.]
    for fold,gs in enumerate(np.array_split(groups,3)):
        mm=m.loc[m.role.eq('calibration')].copy();mm.loc[mm.material_id.isin(gs),'role']='evaluation';a,h0=y.loc[mm.index],h.loc[mm.index];b=fitted(cfg,a,h0,mm,robust);mods={'SourceRobust':b};mods.update({str(p):ResidualHELP(b,p).fit(a,h0,mm) for p in penalties})
        for name,q in mods.items():
            for g,scope,e in pair_rows(a-q.offset(a,h0,mm),mm):rows.append((fold,g,scope,name,e))
    cv=pd.DataFrame(rows,columns=['fold','material','scope','model','rmse']);wide=cv.pivot(index=['fold','material','scope'],columns='model',values='rmse').dropna();ratio=wide.div(wide['SourceRobust'].clip(lower=1e-9),axis=0);s=[]
    for name in ratio:
        v=ratio[name];sc=v.groupby(level='scope').mean();worst=v.groupby(level='material').mean().max();s.append((name,sc['within'],sc['cross'],worst,sc.mean()+.25*worst))
    ss=pd.DataFrame(s,columns=['model','within_ratio','cross_ratio','worst_material_ratio','objective']);ok=ss[(ss.model!='SourceRobust')&(ss.within_ratio<.99)&(ss.cross_ratio<.99)&(ss.worst_material_ratio<1.05)&(ss.objective<1.23)];win=ok.sort_values('objective').iloc[0].model if len(ok) else 'SourceRobust';q=base['b' if robust else 'a']
    if win!='SourceRobust':q=ResidualHELP(q,float(win)).fit(y,h,m).calibrate_bridge(y,h,m)
    return dict(base=base,model=q,selected=win,cv=cv,selection=ss)
