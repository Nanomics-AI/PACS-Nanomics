import numpy as np,pandas as pd
from flexible_response import FlexibleResponse
from help_response import TechnicalResponse

class TransferResponse(FlexibleResponse):
    """Frozen QC fit, explicit unseen plate prediction and bridge-only transfer."""
    def _features(self,h,m):
        mm=m.copy(); unseen=~mm.plate.astype(str).isin(self.plates)
        mm.loc[unseen,'plate']=self.plates[0]
        X,k=super()._features(h,mm)
        X[unseen.to_numpy(),k:]=0
        return X,k
    def fit(self,y,h,m,base=None):
        if base is None and self.kind!='plate':base=TechnicalResponse(self.rank,4,8).fit(y,h,m)
        super().fit(y,h,m,base);self.bridge={};return self
    def offset(self,y,h,m):
        X,k=self._features(h.loc[y.index],m.loc[y.index]); a=(X-self.anchor)@self.b
        for p,b in self.bridge.items():a[m.loc[y.index,'plate'].astype(str).eq(p).to_numpy()]+=b
        return pd.DataFrame(a,index=y.index,columns=y.columns)
    def transform(self,y,h,m):
        t=self.offset(y,h,m);return y-t,t
    def calibrate_bridge(self,y,h,m,shrink=0):
        # Each new-plate bridge material must be present in frozen calibration references.
        self.bridge={};t=self.offset(y,h,m);z=y-t;cal=m.role.eq('calibration');br=m.role.eq('bridge');ref=z.loc[cal].groupby(m.loc[cal,'material_id']).median()
        for p,rows in m.loc[br].groupby('plate'):
            dif=[]
            for g,mm in rows.groupby('material_id'):
                if g in ref.index:dif.append(z.loc[mm.index].median().to_numpy()-ref.loc[g].to_numpy())
            if dif:
                a=np.array(dif);n=np.isfinite(a).sum(0);b=np.nanmedian(a,axis=0);prior=np.nanmedian(b);self.bridge[str(p)]=np.where(n>0,(np.nan_to_num(b)*n+shrink*prior)/np.maximum(n+shrink,1),0)
        return self

def score(y,c,m):
    # Equal weight each independent material and both technical scopes; all finite pair entries.
    rows=[]
    for g,mm in m[m.role.eq('evaluation')].groupby('material_id'):
        a=c.loc[mm.index].to_numpy();p=mm.plate.to_numpy();i,j=np.triu_indices(len(a),1);d=a[i]-a[j];err=np.sqrt(np.nanmean(d*d,axis=1))
        rows.append([np.nanmean(err[mask]) if mask.any() else np.nan for mask in [p[i]==p[j],p[i]!=p[j]]])
    return np.array([np.nanmean(x) if np.isfinite(x).any() else np.nan for x in np.asarray(rows).T])

def select(y,h,m,adaptive=True):
    configs=[(k,p,r) for r in ([1,2,4] if adaptive else [2]) for k,p in [('linear',8),('quad',8),('quad',64),('flex',8),('flex',32),('flex',128)]]
    groups=m.loc[m.role.eq('calibration'),'material_id'].unique();rows=[]
    for fold,gs in enumerate(np.array_split(groups,3)):
        mm=m.copy();mm.loc[~mm.role.eq('calibration'),'role']='unused';mm.loc[mm.role.eq('calibration')&mm.material_id.isin(gs),'role']='evaluation'
        for rank in sorted(set(x[2] for x in configs)):
            base=TechnicalResponse(rank,4,8).fit(y,h,mm)
            for k,p,r in configs:
                if r!=rank:continue
                mod=TransferResponse(k,p,r).fit(y,h,mm,base);c,_=mod.transform(y,h,mm);s=score(y,c,mm);rows.append((k,p,r,fold,*s,np.mean(s)))
    cv=pd.DataFrame(rows,columns=['kind','pen','rank','fold','within','cross','score']);summ=cv.groupby(['kind','pen','rank']).score.agg(['mean','sem']).reset_index();best=summ.loc[summ['mean'].idxmin()];eligible=summ[summ['mean']<=best['mean']+(0.5*best['sem'] if adaptive else 0)].copy();eligible['complexity']=eligible['kind'].map({'linear':0,'quad':1,'flex':2});win=eligible.sort_values(['complexity','rank','mean']).iloc[0];cfg=(win.kind,int(win.pen),int(win['rank']));return TransferResponse(*cfg).fit(y,h,m),cfg,cv
