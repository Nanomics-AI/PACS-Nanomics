"""Experimental QC/HELP technical response model. Inputs are log2 intensities.
No cohort outcomes, study group labels, or study protein values are used for fitting.
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd


def within(x, groups):
    out = np.array(x, float, copy=True)
    for g in np.unique(groups):
        mask = groups == g
        out[mask] -= np.nanmean(out[mask], axis=0)
    return out


def ridge(x, y, penalty, prior=None):
    p = np.zeros(x.shape[1]) if prior is None else prior
    return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y + penalty*p)


class TechnicalResponse:
    def __init__(self, rank=4, help_penalty=4., plate_penalty=8., min_obs=8,
                 min_help_fraction=.8):
        self.rank=rank; self.help_penalty=help_penalty; self.plate_penalty=plate_penalty
        self.min_obs=min_obs; self.min_help_fraction=min_help_fraction

    def _help(self, h, spike):
        a=h.to_numpy(float)-np.asarray(spike,float)[:,None]-self.href
        frac=np.isfinite(a).mean(axis=1)
        if (frac < self.min_help_fraction).any():
            raise ValueError('Insufficient observed HELP peptides; flag samples for QC before correction')
        common=np.nanmedian(a,axis=1)
        shape=a-common[:,None]
        # Missing HELP shape is centered at the reference, not protein-imputed.
        return np.column_stack([common,np.nan_to_num(shape) @ self.axes.T])

    def _design(self,h,meta):
        u=self._help(h[self.help_cols],meta['spike_log2'])
        plates=meta.plate.astype(str).to_numpy()
        if not set(plates).issubset(self.plates):
            raise ValueError('Unknown plate: supply bridge QC calibration, refit, then validate on independent QC')
        raw=np.column_stack([u/self.scale,np.column_stack([(plates==p).astype(float) for p in self.plates])])
        return raw

    def fit(self,protein,help_,meta):
        # Calibration rows ONLY. Distinct material IDs must not be collapsed into one group.
        m=meta.loc[meta.role.eq('calibration')].copy()
        if m.empty or m.material_id.isna().any(): raise ValueError('Calibration material IDs required')
        counts=m.material_id.value_counts(); m=m[m.material_id.map(counts)>=2]
        if len(m)<self.min_obs: raise ValueError('Not enough repeated calibration runs')
        groups=m.material_id.astype(str).to_numpy()
        h=help_.loc[m.index].astype(float)
        finite=h.notna().mean(axis=0)>=self.min_help_fraction
        self.help_cols=h.columns[finite].tolist()
        if len(self.help_cols)<2: raise ValueError('At least two sufficiently observed HELP peptides required')
        h=h[self.help_cols]; a=h.to_numpy()-m.spike_log2.to_numpy(float)[:,None]
        self.href=np.nanmedian(a,axis=0)
        delta=a-self.href; centered=delta-np.nanmedian(delta,axis=1)[:,None]
        contrasts=within(np.nan_to_num(centered),groups)
        _,s,vt=np.linalg.svd(contrasts,full_matrices=False)
        keep=min(self.rank,int(np.sum(s>max(s[0],1e-12)*1e-8)))
        self.axes=vt[:keep]
        u=self._help(h,m.spike_log2)
        self.scale=np.maximum(np.std(within(u,groups),axis=0),.05)
        self.plates=sorted(m.plate.astype(str).unique())
        self.nh=len(self.scale)
        x=self._design(h,m)
        self.anchor=x.mean(axis=0)
        self.proteins=protein.columns.tolist()
        y=protein.loc[m.index].to_numpy(float)
        w=np.array([1/np.sqrt(counts[g]) if g in counts else 1 for g in m.material_id])
        # Normalize group-balanced weights so penalty is in units of effective observations.
        w=w/np.sqrt(np.mean(w*w))
        penalty=np.r_[np.repeat(self.help_penalty,self.nh),np.repeat(self.plate_penalty,len(self.plates))]
        pairs=[]; first=[]; eligible=[]
        for j in range(y.shape[1]):
            ok=np.isfinite(y[:,j]); g=groups[ok]
            if ok.sum():
                _,inverse,n=np.unique(g,return_inverse=True,return_counts=True)
                idx=np.flatnonzero(ok)[n[inverse]>=2]
            else: idx=np.array([],dtype=int)
            if len(idx)<self.min_obs:
                pairs.append(None); first.append(np.zeros(x.shape[1]));eligible.append(False);continue
            gx=groups[idx]; xx=within(x[idx],gx)*w[idx,None]; yy=within(y[idx,j],gx)*w[idx]
            pairs.append((xx,yy)); first.append(ridge(xx,yy,penalty));eligible.append(True)
        self.eligible=np.array(eligible)
        if not self.eligible.any(): raise ValueError('No protein has enough repeated calibration observations')
        # Learn the common technical response from calibrators, not sample-wide endogenous medians.
        prior=np.median(np.array(first)[self.eligible],axis=0)
        # Center plate contrasts so the common intercept cannot be removed.
        prior[self.nh:]-=prior[self.nh:].mean()
        self.beta=np.array([ridge(xx,yy,penalty,prior) if item is not None else np.zeros_like(prior)
                            for item in pairs for xx,yy in ([item] if item is not None else [(None,None)])]).T
        self.beta[self.nh:]-=self.beta[self.nh:].mean(axis=0)
        # Empirical calibration support: warn on extrapolation; do not silently clip corrections.
        self.lo=x[:,:self.nh].min(axis=0);self.hi=x[:,:self.nh].max(axis=0)
        # Check plate connectivity via materials spanning plates.
        edges={p:set() for p in self.plates}
        for _,rows in m.groupby('material_id'):
            ps=set(rows.plate.astype(str));
            for p in ps: edges[p].update(ps)
        reached={self.plates[0]}
        while True:
            nxt=reached.union(*(edges[p] for p in reached))
            if nxt==reached:break
            reached=nxt
        if len(reached)!=len(self.plates):
            raise ValueError('Plate offsets not identifiable: calibration materials do not connect all plates')
        z=within(x,groups)*w[:,None]
        sv=np.linalg.svd(z,compute_uv=False)
        self.audit={'n_calibration':len(m),'n_materials':len(set(groups)),'n_help':len(self.help_cols),
                    'help_factors':self.nh,'n_proteins_fitted':int(self.eligible.sum()),
                    'n_proteins_total':len(self.proteins),'design_rank':int(np.linalg.matrix_rank(z)),
                    'design_columns':z.shape[1],'design_singular_values':sv.tolist()}
        return self

    def transform(self,protein,help_,meta):
        x=self._design(help_.loc[protein.index],meta.loc[protein.index])
        outside=((x[:,:self.nh]<self.lo)|(x[:,:self.nh]>self.hi)).any(axis=1)
        if outside.any():warnings.warn(f'{outside.sum()} samples outside marginal HELP calibration support; inspect before use')
        c=(x-self.anchor) @ self.beta
        correction=pd.DataFrame(c,index=protein.index,columns=self.proteins)
        return protein[self.proteins]-correction,correction,pd.Series(outside,index=protein.index,name='HELP_outside_calibration')


def paired_metrics(raw, corrected, meta):
    # Evaluation rows must have been excluded from training. Exact same-material only.
    ids=meta.index[meta.role.eq('evaluation') & meta.material_id.notna()]
    rows=[]
    for g,m in meta.loc[ids].groupby('material_id'):
        ix=list(m.index)
        for i in range(len(ix)):
            for j in range(i):
                a,b=ix[i],ix[j]; d0=(raw.loc[a]-raw.loc[b]).to_numpy(float);d1=(corrected.loc[a]-corrected.loc[b]).to_numpy(float)
                ok=np.isfinite(d0)&np.isfinite(d1)
                if not ok.any():continue
                rows.append(dict(material_id=g,a=a,b=b,scope='within_plate' if m.loc[a,'plate']==m.loc[b,'plate'] else 'cross_plate',n=int(ok.sum()),raw_rmse=np.sqrt(np.mean(d0[ok]**2)),corrected_rmse=np.sqrt(np.mean(d1[ok]**2)),raw_median_delta=np.median(d0[ok]),corrected_median_delta=np.median(d1[ok])))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--protein',required=True);p.add_argument('--help-intensity',required=True);p.add_argument('--metadata',required=True);p.add_argument('--output',required=True);p.add_argument('--rank',type=int,default=4);p.add_argument('--help-penalty',type=float,default=4);p.add_argument('--plate-penalty',type=float,default=8);a=p.parse_args()
    read=lambda f:pd.read_csv(f,index_col=0)
    y,h,m=map(read,[a.protein,a.help_intensity,a.metadata]);m=m.loc[y.index];h=h.loc[y.index]
    if not (y.index.is_unique and h.index.is_unique and m.index.is_unique):raise ValueError('Unique run IDs required')
    model=TechnicalResponse(a.rank,a.help_penalty,a.plate_penalty).fit(y,h,m)
    out,c,flag=model.transform(y,h,m);d=Path(a.output);d.mkdir(parents=True,exist_ok=True)
    out.to_csv(d/'corrected_log2.csv');c.to_csv(d/'technical_offsets.csv');flag.to_csv(d/'help_support.csv')
    paired_metrics(y,out,m).to_csv(d/'heldout_pair_metrics.csv',index=False)
    pd.DataFrame({'raw_median':y.median(axis=1),'corrected_median':out.median(axis=1),'HELP_median':h.median(axis=1),'plate':m.plate,'role':m.role}).to_csv(d/'intensity_summary.csv')
    pd.Series(model.eligible,index=model.proteins,name='calibration_supported').to_csv(d/'protein_support.csv')
    (d/'fit_audit.json').write_text(json.dumps(model.audit,indent=2))

if __name__=='__main__':main()
