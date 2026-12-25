"""Matched observed repeatability; no technical replicates treated as independent patients.
CV is computed on linear intensity. Raw abundance defines strata for all methods.
"""
import numpy as np,pandas as pd

def write(y,m,offsets,p):
    st=m.role.eq('study'); groups={str(k):g for k,g in m.loc[st].groupby('material_id') if len(g)>=2};rows=[];pairs=[];pr=[]
    if not groups:return {'repeated_materials':0,'triple_or_more':0,'status':'not assessed: no repeated study materials'}
    models={k:y-v for k,v in offsets.items()};rank=y.loc[st].median().rank(pct=True);strata=pd.cut(rank,[0,.25,.5,.75,1],labels=['Q1 low','Q2','Q3','Q4 high'],include_lowest=True)
    for material,g in groups.items():
        raw=y.loc[g.index].to_numpy();valid=np.isfinite(raw).all(0);ii,jj=np.triu_indices(len(g),1);pp=g.plate.to_numpy()
        for name,a in models.items():
            X=a.loc[g.index].to_numpy();z=X[:,valid];vv=np.full(y.shape[1],np.nan)
            if z.size:
                # exponentiate after centering to avoid overflow; CV invariant to positive scale.
                linear=2**(z-z.max(0));vv[valid]=100*linear.std(0,ddof=1)/linear.mean(0)
            rows.append(dict(material_id=material,model=name,replicates=len(g),plates=g.plate.nunique(),matched_complete_proteins=int(valid.sum()),median_CV_pct=float(np.nanmedian(vv)) if valid.any() else np.nan))
            for k,l in zip(ii,jj):
                d=X[k]-X[l];ok=np.isfinite(raw[k])&np.isfinite(raw[l]);a1,b1=pp[k],pp[l]
                if ok.any():pairs.append(dict(material_id=material,model=name,run_a=g.index[k],run_b=g.index[l],plate_a=a1,plate_b=b1,scope='within' if a1==b1 else 'cross',matched_proteins=int(ok.sum()),rmse_log2=float(np.sqrt(np.mean(d[ok]**2))),median_difference_log2=float(np.median(d[ok]))))
            pr.append(pd.DataFrame({'material_id':material,'model':name,'replicates':len(g),'protein_id':y.columns,'CV_pct':vv,'raw_abundance_stratum':strata.to_numpy()}))
    a=pd.DataFrame(rows);a.to_csv(p/'study_material_cv.csv',index=False);b=pd.DataFrame(pairs);b.to_csv(p/'study_material_pair_errors.csv',index=False)
    c=pd.concat(pr,ignore_index=True);c.to_csv(p/'study_material_protein_cv.csv',index=False)
    summary=a.groupby('model').median(numeric_only=True)[['median_CV_pct']].rename(columns={'median_CV_pct':'all_repeat_material_median_CV_pct'});summary['three_or_more_material_median_CV_pct']=a[a.replicates>=3].groupby('model').median(numeric_only=True).median_CV_pct
    if not b.empty:summary=summary.join(b.groupby(['model','scope','material_id']).rmse_log2.mean().groupby(['model','scope']).mean().unstack().add_suffix('_material_mean_RMSE_log2'))
    summary.to_csv(p/'study_material_summary.csv');c.groupby(['model','raw_abundance_stratum'],observed=True).CV_pct.median().to_csv(p/'study_material_abundance_cv.csv')
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        names=list(models);fig,ax=plt.subplots(1,2,figsize=(10,4));a1=a.pivot(index='material_id',columns='model',values='median_CV_pct').reindex(columns=names)
        for _,row in a1.iterrows():ax[0].plot(names,row.values,marker='o',alpha=.35,color='slategray')
        ax[0].plot(names,a1.median().values,marker='o',color='#007f79',lw=2.5,label='Median');ax[0].legend();ax[0].set_ylabel('Matched protein CV (%)');ax[0].set_title('Study technical repeats');ax[0].tick_params(axis='x',rotation=20)
        if not b.empty:
            q=b[b.scope.eq('cross')].groupby(['model','material_id']).rmse_log2.mean().unstack('model').reindex(columns=names)
            for _,row in q.iterrows():ax[1].plot(names,row.values,marker='o',alpha=.35,color='slategray')
            ax[1].plot(names,q.mean().values,marker='o',color='#007f79',lw=2.5,label='Material mean');ax[1].legend()
        ax[1].set_ylabel('Pairwise RMSE (log2)');ax[1].set_title('Cross-plate repeats');ax[1].tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(p/'study_material_repeatability.png',dpi=150);plt.close(fig)
    except (ImportError,RuntimeError,ValueError):pass
    return {'repeated_materials':len(groups),'triple_or_more':sum(len(g)>=3 for g in groups.values()),'status':'descriptive same-cohort metrics; see separate crossfit evidence'}
