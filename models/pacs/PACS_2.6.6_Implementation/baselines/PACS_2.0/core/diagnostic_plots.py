import numpy as np
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_diagnostics(y,h,m,offsets,gmf,rawgmf,out):
    st=m.role.eq('study');ev=m.role.eq('evaluation');mods={n:y-t for n,t in offsets.items()};ix=m.loc[st].sort_values('plate',kind='stable').index;plates=m.loc[ix,'plate'].to_numpy();N=len(ix)
    fig,axs=plt.subplots(len(mods),1,figsize=(max(12,min(28,N*.16)),10),sharex=True,sharey=True,squeeze=False)
    for ax,(name,d) in zip(axs[:,0],mods.items()):
        ax.boxplot([d.loc[i].dropna().to_numpy() for i in ix],showfliers=False);ax.plot(np.arange(1,N+1),h.loc[ix].median(1),'o',ms=2,label='Raw HELP median');ax.plot(np.arange(1,N+1),d.loc[ix].median(1),'.',ms=2,label='Protein median');ax.set_ylabel('log2 intensity');ax.set_title(name,loc='left');ax.legend(fontsize=8)
        for j in np.flatnonzero(plates[1:]!=plates[:-1])+1:ax.axvline(j+.5,ls='--',alpha=.4)
    if N<=100:axs[-1,0].set_xticks(np.arange(1,N+1),ix,rotation=90,fontsize=6)
    else:axs[-1,0].set_xlabel('Samples ordered by plate')
    fig.tight_layout();fig.savefig(out/'sample_intensity.png',dpi=130);plt.close(fig)
    qc_pool=ev if ev.any() else m.role.eq('calibration');qc_scope='Independent evaluation' if ev.any() else 'Calibration QC (in-sample)'
    qc=qc_pool & m.material_id.eq(m.loc[qc_pool,'material_id'].iloc[0]) if qc_pool.any() else qc_pool
    for tag,mask in [('study',st),('QC',qc)]:
        if not mask.any():continue
        ix=m.index[mask];p=m.loc[ix,'plate'];fig,axs=plt.subplots(1,len(mods),figsize=(14,4),sharey=True,squeeze=False)
        for ax,(name,d) in zip(axs[0],mods.items()):ax.boxplot([d.loc[ix[p.eq(k)]].median(1).dropna() for k in p.unique()],labels=p.unique());ax.set_title(name);ax.set_ylabel('Sample median log2');ax.set_xlabel('Plate');ax.tick_params(axis='x',labelrotation=45)
        fig.tight_layout();fig.savefig(out/f'{tag}_plate_intensity.png',dpi=130);plt.close(fig)
        if len(ix)<3:continue
        keep=y.loc[ix].notna().any(axis=0);ref=y.loc[ix,keep].median().to_numpy()
        if keep.sum()<2:continue
        mat=[np.where(np.isfinite(d.loc[ix,keep]),d.loc[ix,keep],ref) for d in mods.values()];pc=PCA(2).fit(np.vstack(mat));labels=m.loc[ix,'biological_group'].fillna('unknown').astype(str) if tag=='study' and 'biological_group' in m else p
        fig,axs=plt.subplots(1,len(mods),figsize=(14,4),sharex=True,sharey=True,squeeze=False)
        for ax,name,a in zip(axs[0],mods,mat):
            z=pc.transform(a)
            for l in labels.unique():ax.scatter(*z[labels.eq(l)].T,s=18,label=l)
            ax.set_title(name);ax.set_xlabel('PC1');ax.set_ylabel('PC2');ax.legend(fontsize=7)
        fig.suptitle(f'{tag} PCA — shared basis, raw feature median fill; QC: {qc_scope}, one repeated material');fig.tight_layout();fig.savefig(out/f'{tag}_PCA.png',dpi=130);plt.close(fig)
    if qc_pool.any():
        fig,ax=plt.subplots(figsize=(7,4))
        for name,d in mods.items():
            vv=[]
            for _,q in m[qc_pool].groupby('material_id'):
                a=d.loc[q.index];a=np.exp2(a-a.max(axis=0));vv.extend((100*a.std()/a.mean()).where(a.count()>=3).dropna())
            if vv:vv=np.sort(vv);ax.plot(vv,np.arange(1,len(vv)+1)/len(vv),label=name)
        ax.set(xlabel=qc_scope+' within-material CV (%)',ylabel='Cumulative fraction');ax.legend();fig.tight_layout();fig.savefig(out/'QC_CV.png',dpi=130);plt.close(fig)
    if gmf is None:return
    fig,axs=plt.subplots(1,2,figsize=(8,4));labels=m.loc[st,'biological_group'].fillna('unknown').astype(str) if 'biological_group' in m else m.loc[st,'plate']
    for ax,(name,g) in zip(axs,[('Raw GMF',rawgmf),('Selected model GMF',gmf)]):
        if g is None or not getattr(g,'converged',False):
            ax.text(.5,.5,'Comparison unavailable / not converged',ha='center',va='center',transform=ax.transAxes);ax.set_title(name);ax.set_axis_off();continue
        z=PCA(2).fit_transform(g.U@g.V.T)
        for l in labels.unique():ax.scatter(*z[labels.eq(l)].T,s=20,label=l)
        ax.set_title(name);ax.set_xlabel('PC1 of UV');ax.set_ylabel('PC2 of UV');ax.legend(fontsize=7)
    fig.suptitle('Actual fitted latent structures; separate bases');fig.tight_layout();fig.savefig(out/'GMF_latent.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(gmf.history);ax.set(xlabel='Iteration',ylabel='Penalized objective',title='GMF convergence');fig.tight_layout();fig.savefig(out/'convergence.png',dpi=130);plt.close(fig)
