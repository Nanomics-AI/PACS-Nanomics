"""Training-only abundance-stratified response pooling for independent Study inference.
Research component, not applied by default. Single-run HELP and plate features
are sufficient at inference; endogenous heldout intensity never enters scores.
"""
import numpy as np
from study_transfer import _metric,_score,_passes

def _suff(Y,X,ids):
    z=Y[ids].T;ok=np.isfinite(z);cnt=ok.sum(1);den=np.maximum(cnt,1);v=X[ids]
    vc=v[None,:,:]-np.einsum('pn,nd->pd',ok,v)[:,None,:]/den[:,None,None]
    rc=np.where(ok,z-np.nansum(z,axis=1)[:,None]/den[:,None],0.)
    w=ok*(cnt[:,None]>=2)
    G=np.einsum('pn,pni,pnj->pij',w,vc,vc);b=np.einsum('pn,pni,pn->pi',w,vc,rc)
    return G,b,np.maximum(cnt-1,0)

def abundance_bins(Y,ids,n_bins=3):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);a=np.nanmedian(Y[ids],axis=0)
    good=np.flatnonzero(np.isfinite(a));bins=np.full(Y.shape[1],-1,int)
    if len(good):
        order=good[np.argsort(a[good],kind='stable')];bins[order]=np.minimum(n_bins-1,np.arange(len(order))*n_bins//len(order))
    return bins

def posterior(G,b,n,bins,reg,share):
    """Leave-target-protein-out prior, group mean normal equation.
    Effective prior precision reg, shrinkage share in [0,1]. No transfer where
    individual protein has <3 observed training contrasts or no bin support.
    """
    p,d=b.shape;I=np.eye(d);prior=np.zeros_like(b)
    if share:
        for k in np.unique(bins[bins>=0]):
            idx=np.flatnonzero((bins==k)&(n>=3));
            if len(idx)<4:continue
            GG=G[idx].sum(0);bb=b[idx].sum(0);nother=len(idx)-1
            prior[idx]=np.linalg.solve(GG[None]-G[idx]+reg*nother*I[None],(bb[None]-b[idx])[...,None])[...,0]
    beta=np.linalg.solve(G+reg*I[None],(b+reg*share*prior)[...,None])[...,0];beta[n<3]=0.
    return beta

CONFIG=[('raw',0.,0.),('fixed',0.,0.)]+[(name,r,s) for name in ('plate','help_plate') for r in (16.,64.) for s in (0.,.5,1.)]
def _name(c):return c[0] if c[0] in ('raw','fixed') else f'{c[0]}_ridge{c[1]:g}_share{c[2]:g}'

def benchmark(y,h,m,qc,base,fit_response,seed=183):
    Y=y.to_numpy(float);qc=np.asarray(qc,bool);st=m.role.eq('study').to_numpy();plates=m.plate.to_numpy();groups={}
    _,flag,X=fit_response(y,h,m,qc,'HELP + plate',return_design='transfer');levels=sorted(set(plates[qc]));P=np.column_stack([plates==k for k in levels]).astype(float);P-=P[qc].mean(0);P/=np.maximum(P[qc].std(0),.15)
    for k,g in m.loc[st].groupby('material_id',sort=True):
        ids=m.index.get_indexer(g.index)
        if len(ids)>=2 and len(set(plates[ids]))>=2:groups[str(k)]=ids
    if len(groups)<9 or not X.shape[1]:return {'reason':'insufficient anchored repeated Study samples'},[],None
    qcids=[m.index.get_indexer(g.index) for _,g in m.loc[qc].groupby('material_id',sort=True)]
    qcids=[g[~flag[g]] for g in qcids]
    designs={'plate':P,'help_plate':X};stats={}
    estimated=(len(groups)+1)*Y.shape[1]*sum(8*(a.shape[1]**2+a.shape[1]+1) for a in designs.values())
    if estimated>384*1024**2:return {'reason':'Research memory guard; use representative training subset','estimated_bytes':int(estimated)},[],None
    for kind,a in designs.items():
        stats[kind]={k:_suff(Y,a,g if kind=='plate' else g[~flag[g]]) for k,g in groups.items()}
        stats[kind]['__QC__']=tuple(sum(v) for v in zip(*[_suff(Y,a,g) for g in qcids]))
    keys=list(np.random.default_rng(seed+732).permutation(sorted(groups)))
    def folds(pool):return [list(v) for v in np.array_split(pool,3) if len(v)]
    def predict(tr,c):
        kind,reg,share=c
        if kind=='raw':return np.zeros_like(Y)
        if kind=='fixed':return base.copy()
        a=designs[kind];t=np.concatenate([groups[k] for k in tr]);ids=np.concatenate([np.flatnonzero(qc),t]);G,b,n=tuple(sum(v) for v in zip(*(stats[kind][k] for k in ['__QC__']+tr)))
        bins=abundance_bins(Y,ids);beta=posterior(G,b,n,bins,reg,share);off=a@beta.T
        outside=~np.isin(plates,plates[ids])|~np.isin(plates,levels);
        if kind=='help_plate':
            valid=ids[~flag[ids]]
            outside|=flag|((a<a[valid].min(0)-.1)|(a>a[valid].max(0)+.1)).any(1)
        off[outside]=base[outside];off[~st]=base[~st];return off
    def evaluate(tr,te,configs,fold):
        r=[]
        for c in configs:
            off=predict(tr,c)
            for k in te:r+=_metric(Y,Y-off,groups[k],plates,k,_name(c),fold)
        return r
    def choose(pool,shared):
        configs=[c for c in CONFIG if shared or c[2]==0.];r=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te]
            if len(tr)<3:continue
            r+=evaluate(tr,te,configs,f)
        good=[]
        for c in configs[2:]:
            v=_score(r,_name(c),'fixed');w=_score(r,_name(c),'raw')
            if _passes(v) and _passes(w):good.append((v['cross_ratio'],c))
        return min(good,key=lambda t:t[0])[1] if good else CONFIG[1]
    r=[];choices=[]
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te];b=choose(tr,False);c=choose(tr,True);choices.append({'fold':f,'ridge':_name(b),'shared':_name(c)})
        q=evaluate(tr,te,CONFIG,f);r+=q
        for label,cc in [('nested_ridge',b),('nested_shared',c)]:r += [dict(x,model=label) for x in q if x['model']==_name(cc)]
    a=_score(r,'nested_shared','nested_ridge');v=_score(r,'nested_shared','fixed');w=_score(r,'nested_shared','raw')
    audit={'scope':'Nested biological sample heldout; QC fixed training reference; same-run HELP + plate only; component ablation against actual fixed T0, not complete original 2.0 pipeline','choices':choices,'shared_vs_ridge':a,'shared_vs_fixed':v,'shared_vs_raw':w,'accepted':bool(_passes(a) and _passes(v) and _passes(w))}
    return audit,r,None
