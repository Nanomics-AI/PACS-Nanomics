"""Exact observed-only QC pair audit, using only held-out runs of a fit.
No cross-material contrasts, no study values, no correction selection here.
"""
import numpy as np
import pandas as pd


def sufficient_pairs(a):
    a=np.asarray(a,float);ok=np.isfinite(a);n=ok.sum(0)
    center=np.divide(np.where(ok,a,0.).sum(0),n,out=np.zeros(a.shape[1]),where=n>0)
    sse=np.sum(n*np.sum(np.where(ok,(a-center)**2,0.),axis=0))
    return float(sse),int(np.sum(n*(n-1)//2))


def heldout_pairs(z,meta,test,fold,model,flag):
    z=np.asarray(z,float);test=np.asarray(test,bool);flag=np.asarray(flag,bool)
    if len(z)!=len(meta) or test.shape!=(len(meta),) or flag.shape!=test.shape:raise ValueError('QC audit shape mismatch')
    out=[]
    for mat,g in meta.loc[test].groupby('material_id',sort=True):
        ids=meta.index.get_indexer(g.index);total,n=sufficient_pairs(z[ids]);within=0.;nw=0
        for _,block in g.groupby('plate',sort=True):
            ix=meta.index.get_indexer(block.index);s,k=sufficient_pairs(z[ix]);within+=s;nw+=k
        for scope,sse,cnt in [('within',within,nw),('cross',max(0.,total-within),n-nw)]:
            if cnt:
                out.append(dict(fold=int(fold),material_id=str(mat),scope=scope,model=model,sse=float(sse),n=int(cnt),rmse=float(np.sqrt(sse/cnt)),heldout_runs=len(ids),supported_runs=int((~flag[ids]).sum())))
    return out


def summarize(rows,selected):
    result={'scope':'Same QC selection folds, both members of each pair held out; not external validation. Calibration is unchanged.','selected_family':selected,'assessment':{},'passed':None}
    if not rows:return result
    df=pd.DataFrame(rows)
    for scope,g in df.groupby('scope'):
        a=g.groupby('model')[['sse','n']].sum();e=np.sqrt(a.sse/a.n)
        if selected not in e or 'No correction' not in e:continue
        raw=float(e['No correction']);corr=float(e[selected]);ratio=corr/raw if raw>1e-12 else (1. if corr<=1e-12 else None)
        result['assessment'][scope]={'raw_RMSE':raw,'selected_RMSE':corr,'ratio':ratio,'matched_cells':int(a.loc[selected,'n'])}
    supported=[v for v in result['assessment'].values() if v['matched_cells']>=30]
    if supported:result['passed']=bool(all(v['ratio'] is not None and v['ratio']<=1.02 for v in supported) and np.mean([v['ratio'] for v in supported if v['ratio'] is not None])<.99)
    return result
