"""Matched observed-cell diagnostics. Never a normalization selection objective.
Raw-reference PCA axes and within-material contrasts separate technical repeatability
from across-patient variability. All values log2 except where explicitly labelled.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def finite_median(a,axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(a,axis=axis)


def raw_projection(arrays):
    """Fit PCA on raw only; transform all versions with the same mean and axes."""
    a=np.asarray(arrays[0],float)
    if a.ndim!=2 or min(a.shape)<2 or not np.isfinite(a).all():raise ValueError('PCA needs a finite matrix with >=2 rows and columns')
    if any(np.shape(x)!=a.shape or not np.isfinite(x).all() for x in arrays):raise ValueError('Unmatched PCA input')
    pca=PCA(n_components=2,svd_solver='full' if min(a.shape)<=150 else 'randomized',random_state=183).fit(a)
    proj=[pca.transform(x) for x in arrays]
    # Center each matrix separately ONLY for energy; coordinate transform above stays raw-reference.
    energy=[]
    for x,z in zip(arrays,proj):
        den=float(np.sum((x-x.mean(0))**2));num=float(np.sum((z-z.mean(0))**2))
        energy.append(float(np.clip(num/den,0,1)) if den>1e-12 else np.nan)
    return proj,energy


def same_sample_residual(a,groups,mask=None):
    """Each observed protein centered using other observed runs of that biological sample.
    Never fills a missing observation; proteins observed fewer than twice are NA.
    """
    a=np.asarray(a,float);v=a.copy()
    if mask is not None:v=np.where(mask,v,np.nan)
    z=np.full_like(v,np.nan)
    for ix in groups:
        if len(ix)<2:continue
        b=v[ix];ok=np.isfinite(b);n=ok.sum(0);mu=np.divide(np.nansum(b,0),n,out=np.zeros(b.shape[1]),where=n>0)
        z[ix]=np.where(ok&(n>=2),b-mu,np.nan)
    return z


def pair_summary(arrays,groups,plates,observed):
    """Matched-pair SSE using exact centered sufficient statistics.
    Sum_(i<j)(x_i-x_j)^2 = n * sum_i (x_i-mean(x))^2.
    Cross-plate = all pairs minus within-plate pairs. No quadratic pair matrix.
    """
    def totals(ix):
        ok=observed[ix];cnt=ok.sum(0,dtype=np.int64);n=int((cnt*(cnt-1)//2).sum());values=[]
        for x in arrays:
            a=x[ix]
            if not np.isfinite(a[ok]).all():raise ValueError('A correction removed an observed comparison cell')
            mu=np.divide(np.where(ok,a,0.).sum(0),cnt,out=np.zeros(a.shape[1]),where=cnt>0)
            z=np.where(ok,a-mu,0.)
            values.append(float(np.sum(cnt*np.sum(z*z,axis=0))))
        return n,np.array(values)
    result=[]
    for ix in groups:
        n,ss=totals(ix);nw=0;sw=np.zeros(len(arrays))
        for p in np.unique(plates[ix]):
            j=ix[plates[ix]==p]
            if len(j)<2:continue
            a,b=totals(j);nw+=a;sw+=b
        for scope,k,v in [('all',n,ss),('cross',n-nw,np.maximum(0.,ss-sw)),('within',nw,sw)]:
            if k:result.append((scope,k,np.sqrt(v/k).tolist()))
    return result


def _plot_pc(proj,names,labels,energy,out,title):
    fig,axs=plt.subplots(1,len(names),figsize=(4.4*len(names),4.2),sharex=True,sharey=True,squeeze=False)
    levels=pd.unique(labels);markers=['o','s','^','D','v','P','X','<','>','h']
    for j,(ax,z,name) in enumerate(zip(axs[0],proj,names)):
        for k,l in enumerate(levels):
            sel=labels==l;ax.scatter(z[sel,0],z[sel,1],s=23,alpha=.8,label=str(l),marker=markers[k%len(markers)])
        ax.axhline(0,c='grey',lw=.6);ax.axvline(0,c='grey',lw=.6);ax.set(title=f'{name}\n{energy[j]:.1%} centered energy in raw PC1–2',xlabel='Raw-reference PC1',ylabel='Raw-reference PC2')
    if len(levels)<=12:axs[0,-1].legend(title='Plate',fontsize=7,loc='best')
    fig.suptitle(title);fig.tight_layout();fig.savefig(out,dpi=150);plt.close(fig)


def write(y,h,m,offsets,out,gmf=None,rawgmf=None):
    names=list(offsets); Y=y.to_numpy(float);arrays=[(y-offsets[k]).to_numpy(float) for k in names];obs=np.isfinite(Y)
    if any(not np.array_equal(np.isfinite(a),obs) for a in arrays):raise ValueError('Diagnostic requires identical observed support')
    records=[];metrics=[]
    plates=m.plate.astype(str).to_numpy();roles=m.role.astype(str).to_numpy()
    # QC references pooled by confirmed original biological sample ID; do not mix QC types.
    qc=np.flatnonzero(np.isin(roles,['calibration','evaluation'])); qc_cal=np.flatnonzero(roles=='calibration')
    hvals=h.to_numpy(float);hcenter=finite_median(hvals[qc_cal],axis=0) if len(qc_cal) and hvals.shape[1] else np.full(hvals.shape[1],np.nan)
    help_dev=finite_median(hvals-hcenter,axis=1) if hvals.shape[1] else np.full(len(Y),np.nan)
    for tag,ix in [('QC',qc),('Study',np.flatnonzero(roles=='study'))]:
        if not len(ix):continue
        grouped=m.iloc[ix].groupby('material_id',sort=True).indices
        groups=[ix[np.asarray(g,int)] for g in grouped.values() if len(g)>=2]
        repeated=np.concatenate(groups) if groups else np.array([],int)
        # All sample medians on exactly the same raw observation positions.
        for i in ix:
            mask=obs[i]
            for k,a in zip(names,arrays):records.append(dict(scope=tag,run_id=y.index[i],plate=plates[i],material_id=m.material_id.iloc[i],model=k,observed=int(mask.sum()),median_log2=finite_median(a[i,mask]) if mask.any() else np.nan,median_offset_log2=finite_median(Y[i,mask]-a[i,mask]) if mask.any() else np.nan,HELP_reference_deviation_log2=help_dev[i]))
        residuals=[same_sample_residual(a,groups,obs) for a in arrays]
        # Quantify raw to selected on matched repeated sample-protein cells, not arbitrary patient dispersion.
        if len(repeated):
            valid=np.isfinite(residuals[0][repeated]);ps=pair_summary(arrays,groups,plates,obs)
            for j,(k,r) in enumerate(zip(names,residuals)):
                for scope in ('all','cross','within'):
                    p=[x for x in ps if x[0]==scope]
                    if p:metrics.append(dict(scope=tag,metric='same_sample_pair_RMSE_'+scope,model=k,value=float(np.mean([x[2][j] for x in p])),n=len(p),matched_pairs=sum(x[1] for x in p)))
                metrics.append(dict(scope=tag,metric='within_sample_centered_RMS',model=k,value=float(np.sqrt(np.mean(r[repeated][valid]**2))) if valid.any() else np.nan,n=int(valid.sum()),matched_pairs=np.nan))
            # Technical residual PCA: retain proteins with >=2 valid runs and enough coverage;
            # zero fill explicitly means no observed contrast, not an imputed biological intensity.
            keep=valid.mean(0)>=.8
            if keep.sum()>=2 and len(repeated)>=3:
                arr=[np.nan_to_num(r[repeated][:,keep],nan=0.) for r in residuals];z,en=raw_projection(arr)
                _plot_pc(z,names,plates[repeated],en,out/f'{tag}_technical_repeat_PCA.png',f'{tag}: same-sample centered observed contrasts — {keep.sum()} proteins; missing contrasts shown as zero')
                for k,e in zip(names,en):metrics.append(dict(scope=tag,metric='technical_PCA_centered_energy_in_raw_PC1_2',model=k,value=e,n=int(keep.sum()),matched_pairs=np.nan))
        # Compact median and offset view; HELP deviation has its own panel and scale.
        order=ix[np.argsort(plates[ix],kind='stable')];x=np.arange(len(order));fig,axs=plt.subplots(3,1,figsize=(max(11,min(22,len(order)*.24)),8),sharex=True)
        for k,a in zip(names,arrays):
            axs[0].plot(x,finite_median(a[order],1),'.-',ms=3,lw=.8,label=k)
            if k!='Raw':axs[1].plot(x,finite_median(Y[order]-a[order],1),'.-',ms=3,lw=.9,label=k)
        axs[2].plot(x,help_dev[order],'.-',ms=4,lw=.8,c='#9467bd');axs[0].set_ylabel('Protein median log2');axs[1].set_ylabel('Removed median log2');axs[2].set_ylabel('HELP log2 deviation');axs[1].axhline(0,c='grey',lw=.7);axs[2].axhline(0,c='grey',lw=.7)
        axs[0].legend(fontsize=8);axs[1].legend(fontsize=8)
        for j in np.flatnonzero(plates[order][1:]!=plates[order][:-1])+1:
            for ax in axs:ax.axvline(j-.5,c='grey',ls='--',alpha=.3)
        if len(order)<=100:axs[2].set_xticks(x,y.index[order],rotation=90,fontsize=6)
        axs[2].set_xlabel('Runs ordered by plate');fig.suptitle(f'{tag}: matched medians and actual applied correction (HELP on separate reference scale)');fig.tight_layout();fig.savefig(out/f'{tag}_matched_medians.png',dpi=150);plt.close(fig)
        # Per-run box plot of within-original-sample deviations where verified repeats exist.
        if len(repeated):
            order=repeated;fig,axs=plt.subplots(len(names),1,figsize=(max(11,min(24,len(order)*.23)),3.1*len(names)),sharex=True,sharey=True,squeeze=False)
            for ax,k,r in zip(axs[:,0],names,residuals):
                ax.boxplot([r[i,np.isfinite(r[i])] for i in order],showfliers=False);ax.axhline(0,c='grey',lw=.7);ax.set_ylabel('Within-sample log2');ax.set_title(k,loc='left')
                for j in np.flatnonzero(m.material_id.iloc[order].to_numpy()[1:]!=m.material_id.iloc[order].to_numpy()[:-1])+1:ax.axvline(j+.5,c='grey',ls='--',alpha=.3)
            if len(order)<=100:axs[-1,0].set_xticks(np.arange(1,len(order)+1),y.index[order],rotation=90,fontsize=6)
            axs[-1,0].set_xlabel('Verified repeat runs, grouped by original biological sample');fig.suptitle(f'{tag}: observed within-sample intensity contrasts');fig.tight_layout();fig.savefig(out/f'{tag}_within_sample_boxplot.png',dpi=150);plt.close(fig)
    pd.DataFrame(records).to_csv(out/'matched_sample_medians.csv',index=False)
    # Raw and selected U V^T are in protein abundance coordinates, independent of factor rotation.
    if gmf is not None and rawgmf is not None and gmf.converged and rawgmf.converged:
        lat=[rawgmf.U@rawgmf.V.T,gmf.U@gmf.V.T];st=np.flatnonzero(roles=='study');z,en=raw_projection(lat)
        _plot_pc(z,['Raw GMF','Selected GMF'],plates[st],en,out/'GMF_latent.png','Actual matched GMF latent reconstruction — common raw-reference PCA basis')
        groups=[np.asarray(v,int) for v in m.iloc[st].groupby('material_id',sort=True).indices.values() if len(v)>=2];rr=np.concatenate(groups) if groups else np.array([],int)
        for k,x,e in zip(['Raw GMF','Selected GMF'],lat,en):
            metrics.append(dict(scope='Study latent',metric='centered_energy_in_raw_PC1_2',model=k,value=e,n=len(x),matched_pairs=np.nan))
            if len(rr):
                c=same_sample_residual(x,groups);v=np.isfinite(c[rr]);metrics.append(dict(scope='Study latent',metric='within_sample_latent_RMS',model=k,value=float(np.sqrt(np.mean(c[rr][v]**2))),n=int(v.sum()),matched_pairs=np.nan))
        if len(rr)>=3:
            a=[same_sample_residual(x,groups)[rr] for x in lat];z,en=raw_projection(a);_plot_pc(z,['Raw GMF','Selected GMF'],plates[st][rr],en,out/'GMF_technical_repeat_PCA.png','Model latent: within-original-sample contrasts, same raw-reference axes (diagnostic only)')
    pd.DataFrame(metrics,columns=['scope','metric','model','value','n','matched_pairs']).to_csv(out/'matched_technical_metrics.csv',index=False)
