"""Module-level comparison with known synthetic truth; DYF subset has no truth."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT/'tests')]
from routine import fit_response
from study_transfer import transfer,_metric
from repeat_latent import repeat_latent
from hybrid_repeat import hybrid_repeat
from test_study_transfer import fixture

def simulate(seed,kind):
    y,h,m,B,T=fixture(seed=seed,kind='transfer' if kind=='mixed' else 'null',p=120);r=np.random.default_rng(seed+187);L=r.normal(0,.30,(3,120));L[:,:40]=0
    if kind=='mixed':
        for _,g in m[m.role.eq('study')].groupby('material_id'):
            ii=m.index.get_indexer(g.index)
            if len(ii)<2:continue
            u=r.normal(0,1,(len(ii),3));u-=u.mean(0);a=u@L;T[ii]+=a;y.iloc[ii]+=a
    return y,h,m,B,T

def report_case(name,y,h,m,B,T,folder):
    folder.mkdir(parents=True,exist_ok=True);qc=m.role.eq('calibration');st=m.role.eq('study');base,_=fit_response(y,h,m,qc,'HELP + plate');prior,ta=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,folder);prior,la=repeat_latent(y,m,base,prior,ta,folder,183);out,a=hybrid_repeat(y,h,m,qc,base,prior,fit_response,183,folder/'hybrid',ta,la)
    Y=y.to_numpy();ok=np.isfinite(Y);s=st.to_numpy();q=qc.to_numpy();rep=m.material_id.map(m.material_id.value_counts()).gt(1).to_numpy()&s
    def cv(v):
        n=np.isfinite(v).sum(0);z=np.exp2(v);return np.divide(np.nanstd(z,axis=0,ddof=1),np.nanmean(z,axis=0),out=np.full(v.shape[1],np.nan),where=n>=2)*100
    def rms(v,mask):return float(np.sqrt(np.mean(v[mask]**2)))
    rows=[]
    for label,off in [('Raw',np.zeros_like(base)),('Fixed T0',base),('2.0 technical modules',prior),('2.1 gated hybrid',out)]:
        corr=Y-off;ms=[];cv3=[];rmses=[]
        for k,g in m[rep].groupby('material_id'):
            ii=m.index.get_indexer(g.index);v=corr[ii];cvv=np.nanmedian(cv(np.where(np.isfinite(v).all(0),v,np.nan)));ms.append(cvv)
            if len(ii)==3:cv3.append(cvv)
            e=_metric(Y,corr,ii,m.plate.to_numpy(),k,label,0);rmses.extend(row['rmse'] for row in e if row['scope']=='cross')
        row=dict(case=name,model=label,all_repeat_CV=float(np.median(ms)),triple_CV=float(np.median(cv3)),paired_RMSE_in_sample=float(np.mean(rmses)),QC_CV=float(np.nanmedian(cv(corr[q]))))
        if B is not None:
            row.update(abundance_rmse=rms(corr-B,ok&s[:,None]),technical_error=rms(off-T,ok&s[:,None]),offtarget_rmse=rms(off,ok&s[:,None]&(np.arange(Y.shape[1])[None,:]<Y.shape[1]//3)))
            bi=m.biological_group.to_numpy();a1=np.nanmean(corr[s&(bi=='S')],0)-np.nanmean(corr[s&(bi=='HC')],0);bt=np.nanmean(np.where(ok,B,np.nan)[s&(bi=='S')],0)-np.nanmean(np.where(ok,B,np.nan)[s&(bi=='HC')],0);row['biological_FC_rmse']=float(np.sqrt(np.nanmean((a1-bt)**2)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'comparison.csv',index=False);print(name,a,flush=True);print(pd.DataFrame(rows).to_string(index=False),flush=True)
    assert np.array_equal(out[q],prior[q]);assert np.array_equal(out[s&~rep],prior[s&~rep]);return rows

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'mixed';folder=ROOT/'QA_2_1'/name
    if name=='dyf':
        p=ROOT/'QA_2_0/final_integrated_dyf/joint/Prepared_Inputs';y,h,m=[pd.read_csv(p/f,index_col=0) for f in ['protein.csv','help-intensity.csv','metadata.csv']];m.plate=m.plate.astype(str);m.biological_group=m.biological_group.fillna('');m['spike_log2']=0.;B=T=None
    else:y,h,m,B,T=simulate(20261221 if name in ('mixed','null') else int(name),'null' if name=='null' else 'mixed')
    report_case(name,y,h,m,B,T,folder)
