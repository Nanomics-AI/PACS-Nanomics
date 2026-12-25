"""Repeated-material anchored technical transport. All intensities log2.
Technical training uses only within-material contrasts; no disease-label target.
Nested material folds are internal evidence, not external validation. QC reference
is frozen, and the fitted transport is only applied to Study rows.
"""
import json,hashlib
import numpy as np
import pandas as pd

# Fixed candidate grid; ridge is relative to mean per-material design information.
CANDIDATES=[('fixed',0.,0.)]+[(kind,ridge,w) for kind in ('plate','help_plate','plate_direct','help_plate_direct') for ridge in (.1,1.,10.) for w in (.5,1.)]


def _stats(Y,X,ids):
    z=Y[ids].T; v=X[ids]; ok=np.isfinite(z); cnt=ok.sum(1); den=np.maximum(cnt,1)
    vc=v[None,:,:]-np.einsum('pn,nd->pd',ok,v)[:,None,:]/den[:,None,None]
    rc=np.where(ok,z-np.nansum(z,1)[:,None]/den[:,None],0.)
    # Each material has at most unit effective weight per protein regardless of replicate count.
    w=ok*(cnt[:,None]>=2)/np.maximum(cnt-1,1)[:,None]
    G=np.einsum('pn,pni,pnj->pij',w,vc,vc); R=np.einsum('pn,pni,pn->pi',w,vc,rc)
    n=(cnt>=2)&(np.trace(G,axis1=1,axis2=2)>1e-10)
    return G,R,n.astype(int)


def _fit(parts,train,reg):
    G,R,n=(sum(parts[k][j] for k in train) for j in range(3)); d=G.shape[1]
    if not d:return np.zeros((0,len(n))),n
    # Ridge to zero additional response, i.e. QC anchor. Restrict weak directions.
    ev,V=np.linalg.eigh(G); keep=ev>np.maximum(ev[:,-1:]*1e-5,1e-9)
    scale=np.maximum(np.trace(G,axis1=1,axis2=2)/d,1e-8)
    rhs=np.einsum('pji,pj->pi',V,R)
    b=np.einsum('pij,pj->pi',V,np.where(keep,rhs/(np.maximum(ev,0)+reg*scale[:,None]),0.))
    b[n<3]=0
    return b.T,n


def _metric(A,B,ids,plates,mat,model,fold):
    rows=[]; ii,jj=np.triu_indices(len(ids),1); i,j=ids[ii],ids[jj]
    raw=A[i]-A[j]; corrected=B[i]-B[j]; valid=np.isfinite(raw)
    # Validation may never discard a pair just because a candidate is nonfinite.
    if np.any(valid & ~np.isfinite(corrected)):
        raise ValueError("Nonfinite corrected contrast at an observed validation pair")
    for scope,sel in [('cross',plates[i]!=plates[j]),('within',plates[i]==plates[j])]:
        w=valid&sel[:,None]; n=int(w.sum())
        if n:
            # Hash the exact pair/protein support, including shape; same counts
            # alone do not establish that two policies evaluated the same cells.
            support=valid[sel];digest=hashlib.sha256(str(support.shape).encode()+np.packbits(support,axis=None).tobytes()).hexdigest()
            sse=float(np.sum(np.where(w,corrected**2,0.)))
            rows.append(dict(material_id=mat,scope=scope,model=model,fold=fold,n=n,pair_support_sha256=digest,sse=sse,rmse=float(np.sqrt(sse/n))))
    return rows


def _score(rows,candidate,reference="fixed"):
    # Match all materials, scopes, folds and observed-pair counts before
    # comparing error. Avoid repeatedly constructing pandas frames in tuning.
    aa={};bb={}
    for row in rows:
        model=row.get('model')
        if model not in (reference,candidate):continue
        try:
            k=(row['material_id'],row['scope'],row['fold']);n=row['n'];v=row['rmse']
            if not np.isfinite(n) or n<=0 or not np.isfinite(v) or v<0:return None
        except (KeyError,TypeError,ValueError):return None
        dest=aa if model==reference else bb
        if k in dest:return None
        signature=row.get('pair_support_sha256')
        # Allow historical records only when BOTH lack the new signature.
        if signature is not None and (not isinstance(signature,str) or len(signature)!=64):return None
        dest[k]=(n,v,signature)
        if candidate==reference:bb[k]=(n,v,signature)
    if not aa or aa.keys()!=bb.keys() or any(aa[k][0]!=bb[k][0] or aa[k][2]!=bb[k][2] for k in aa):return None
    scopes=np.array([k[1] for k in aa]);a=np.array([v[1] for v in aa.values()]);bv=np.array([bb[k][1] for k in aa]);ratio=np.divide(bv,a,out=np.where(bv<=1e-12,1.,np.inf),where=a>1e-12)
    cross=ratio[scopes=='cross']; within=ratio[scopes=='within'];
    if not np.isfinite(ratio).all():return None
    if len(cross)<3:return None
    return dict(cross_ratio=float(np.mean(cross)),within_ratio=float(np.mean(within)) if len(within) else None,improved_fraction=float(np.mean(cross<1)),worst_ratio=float(np.max(ratio)),max_excess_log2=float(np.max(bv-a)),n_cross=len(cross))


def _passes(s):
    return s is not None and s['cross_ratio']<.99 and s['improved_fraction']>=.6 and (s['worst_ratio']<=1.10 or s['max_excess_log2']<=.05) and (s['within_ratio'] is None or s['within_ratio']<=1.02)


def _key(cfg):return 'fixed' if cfg[0]=='fixed' else f'{cfg[0]}_ridge{cfg[1]:g}_weight{cfg[2]:g}'


def transfer(y,h,m,qc,st,selected,base,fit_response,seed,p,pooled=False):
    """Return candidate Study offsets, internal OOF audit and application state.
    No study rows contribute to the QC reference or baseline; no heldout material
    contributes to transfer sufficient statistics, hyperparameter selection or range.
    """
    candidates=list(CANDIDATES)
    if pooled:candidates += [(kind,reg,1.) for kind in ('pooled_plate_direct','pooled_help_plate_direct') for reg in (16.,64.)]
    p.mkdir(parents=True,exist_ok=True); Y=y.to_numpy(float); st=np.asarray(st,bool); qc=np.asarray(qc,bool); plates=m.plate.to_numpy()
    audit={'pooled_response_candidate_enabled':bool(pooled),'attempted':False,'accepted':False,'scope':'Nested grouped Study-material CV; internal release gate, not independent external validation','minimum_materials':9,'policy':'Study cross-plate RMSE < 0.99 fixed; >=60% materials improved; worst <=1.10 or maximum absolute RMSE increase <=0.05 log2; within-plate <=1.02 when measurable; must also improve raw cross-plate mean ratio by 1%'}
    def finish(off,**kw):
        audit.update(kw);(p/'study_transfer_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));return off,audit
    _,flag,X=fit_response(y,h,m,qc,'HELP + plate',return_design='transfer')
    if not X.shape[1]:return finish(base,reason='No supported HELP design')
    # Plate-only candidate needs no extra HELP variation but retains QC coverage support.
    levels=sorted(set(plates[qc])); P=np.column_stack([plates==k for k in levels]).astype(float); P-=P[qc].mean(0); P[flag]=0.
    Xs={'plate':P,'help_plate':X,'plate_direct':P,'help_plate_direct':X}; A=Y-base
    groups={}; excluded=[]
    for mat,g in m.loc[st].groupby('material_id',sort=True):
        ids=m.index.get_indexer(g.index)
        # Never assume two differently labelled biological groups represent one material.
        if 'biological_group' in g and g.biological_group.dropna().nunique()>1:
            excluded.append(str(mat));continue
        ids=ids[~flag[ids]]
        if len(ids)>=2 and len(set(plates[ids]))>=2 and (np.isfinite(Y[ids]).sum(0)>=2).any():groups[str(mat)]=ids
    audit.update(n_repeated_materials=len(groups),excluded_conflicting_group_ids=excluded,unsupported_study_runs=int((flag&st).sum()),design_support='QC-centered HELP reference; Study training-material range and QC plate membership gate; no held-out endogenous values used')
    if len(groups)<9:return finish(base,reason='Fewer than nine supported cross-plate repeated study materials; keep 1.9 QC path')
    # Bound additional per-material statistics memory; do not silently OOM large cohorts.
    estimated=int(len(groups)*Y.shape[1]*sum((v.shape[1]**2+v.shape[1]+1)*8 for v in Xs.values()))
    audit['estimated_statistics_bytes']=estimated
    if pooled:estimated += int((len(groups)+1)*Y.shape[1]*sum((v.shape[1]**2+v.shape[1]+1)*8 for v in (P,X)))
    audit['estimated_statistics_bytes']=estimated
    if estimated>384*1024**2:return finish(base,reason='Repeated-material statistic memory guard; split representative training subset or use legacy path')
    audit['attempted']=True
    # Include all repeats for evaluation, including unsupported runs (zero increment).
    allids={k:np.flatnonzero(st&m.material_id.eq(k).to_numpy()) for k in groups}
    stats={kind:{k:_stats(Y if kind.endswith('_direct') else A,x,ids) for k,ids in groups.items()} for kind,x in Xs.items()}
    # Absolute ridge on standardized plate and HELP coordinates. QC enters as
    # separate within-material contrasts, never as a second abundance likelihood.
    # Use observed-only unweighted contrast sums for the pooled candidate.
    pooled_qc={}
    if pooled:
        from shared_response_prior import _suff
        Pstd=P/np.maximum(P[qc].std(0),.15)
        Xs.update(pooled_plate_direct=Pstd,pooled_help_plate_direct=X)
        for kind in ('pooled_plate_direct','pooled_help_plate_direct'):
            x=Xs[kind];stats[kind]={k:_suff(Y,x,ids) for k,ids in groups.items()}
            qids=[m.index.get_indexer(g.index) for _,g in m.loc[qc].groupby('material_id',sort=True)]
            qids=[i[~flag[i]] for i in qids]
            pooled_qc[kind]=tuple(sum(t) for t in zip(*[_suff(Y,x,i) for i in qids]))

    keys=np.array(sorted(groups)); rng=np.random.default_rng(seed+732); keys=rng.permutation(keys)
    def folds(keys):return [list(v) for v in np.array_split(keys,min(3,len(keys))) if len(v)]
    fit_cache={};cache_train=None
    def predictions(cfg,train):
        nonlocal cache_train
        # Reuse identical protein-wise ridge fits across shrinkage weights.
        key=tuple(train)
        if key!=cache_train:fit_cache.clear();cache_train=key
        if cfg[0]=='fixed':return np.zeros_like(base),np.zeros(Y.shape[1],int)
        kind,reg,w=cfg;x=Xs[kind]; ck=(kind,reg)
        if ck not in fit_cache:
            if kind.startswith('pooled_'):
                G,R,n=tuple(q+sum(stats[kind][k][j] for k in train) for j,q in enumerate(pooled_qc[kind]))
                # Study support is still mandatory; QC-only fit cannot masquerade as transfer.
                study_n=sum((stats[kind][k][2]>0).astype(int) for k in train)
                beta=np.linalg.solve(G+reg*np.eye(G.shape[1]),R[...,None])[...,0];beta[study_n<3]=0.
                fit_cache[ck]=(beta.T,study_n)
            else:fit_cache[ck]=_fit(stats[kind],train,reg)
        beta,n=fit_cache[ck];inc=w*(x@beta-base if kind.endswith('_direct') else x@beta)
        inc[:,n<3]=0.
        # Only directions/levels seen in training material contrasts; clamp extrapolation
        # by withholding, rather than substituting a fictitious observation.
        tr=np.concatenate([groups[k] for k in train]); seen=set(plates[tr]); outside=flag|~np.isin(plates,list(seen))
        if 'help_plate' in kind:outside |= ((x<x[tr].min(0)-.1)|(x>x[tr].max(0)+.1)).any(1)
        inc[outside|~st]=0.
        return inc,n
    def evaluate_inc(inc,te,name,fold):
        B=A-inc
        return [row for k in te for row in _metric(A,B,allids[k],plates,k,name,fold)]
    def prot_error(B,k):
        ids=allids[k];ii,jj=np.triu_indices(len(ids),1);i,j=ids[ii],ids[jj];cross=plates[i]!=plates[j];d=B[i[cross]]-B[j[cross]];n=np.isfinite(d).sum(0)
        return np.divide(np.nansum(d*d,axis=0),n,out=np.full(Y.shape[1],np.nan),where=n>0)
    def predict_selected(pick,train):
        result=np.zeros_like(base);ns=np.zeros(Y.shape[1],int)
        for k in np.unique(pick):
            if k==0:continue
            ix=pick==k;inc,n=predictions(candidates[k],train);result[:,ix]=inc[:,ix];ns[ix]=n[ix]
        return result,ns
    def choice_label(pick):
        ix=np.unique(pick)
        return _key(candidates[ix[0]]) if len(ix)==1 else 'protein_specific_mixture'
    def choose(pool):
        rows=[]; pe=np.full((len(candidates),len(pool),Y.shape[1]),np.nan); raw_pe=np.stack([prot_error(Y,k) for k in pool]);loc={k:i for i,k in enumerate(pool)}
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te]
            if len(tr)<3:continue
            for i,cfg in enumerate(candidates):
                inc,_=predictions(cfg,tr);rows.extend(evaluate_inc(inc,te,_key(cfg),f))
                for k in te:pe[i,loc[k]]=prot_error(A-inc,k)
            rows.extend(row for k in te for row in _metric(A,Y,allids[k],plates,k,'raw',f))
        good=[]
        for i,cfg in enumerate(candidates[1:],1):
            sc=_score(rows,_key(cfg));raw_sc=_score(rows,_key(cfg),'raw')
            if _passes(sc) and raw_sc is not None and raw_sc['cross_ratio']<.99:good.append((sc['cross_ratio'],i))
        # Protein-specific mixture based solely on inner crossfit. Require strong
        # per-protein support and meaningful improvements over raw and Fixed T0.
        # The outer heldout materials assess this complete adaptive policy.
        valid=np.isfinite(pe)&np.isfinite(pe[0])[None,:,:]&np.isfinite(raw_pe)[None,:,:]
        n=valid.sum(1);ss=np.sum(np.where(valid,pe,0.),1);fs=np.sum(np.where(valid,pe[0][None,:,:],0.),1);rs=np.sum(np.where(valid,raw_pe[None,:,:],0.),1)
        frac=np.divide((valid&(pe<pe[0][None,:,:])).sum(1),n,out=np.zeros_like(ss),where=n>0)
        delta=np.sqrt(np.divide(fs,n,out=np.zeros_like(fs),where=n>0))-np.sqrt(np.divide(ss,n,out=np.zeros_like(ss),where=n>0))
        ok=(n>=6)&(frac>=.6)&(ss<.95**2*fs)&(ss<.95**2*rs)&(delta>=.015)
        # A priori candidate order resolves exact numerical ties.
        scores=np.divide(ss,n,out=np.full_like(ss,np.inf),where=n>0);scores[~ok]=np.inf
        scores[0]=np.inf; best=np.argmin(scores,axis=0);best=np.where(np.isfinite(scores[best,np.arange(Y.shape[1])]),best,0)
        # Preserve the best validated global option if the stricter mixture is not
        # competitive on inner folds. These are tuning scores, not independent results.
        mixrows=[]
        for f,te in enumerate(folds(pool)):
            tr=[k for k in pool if k not in te]
            if len(tr)<3:continue
            inc,_=predict_selected(best,tr);mixrows.extend(evaluate_inc(inc,te,'protein_specific_mixture',f))
        rows+=mixrows;mixscore=_score(rows,'protein_specific_mixture');mixraw=_score(rows,'protein_specific_mixture','raw')
        if _passes(mixscore) and mixraw is not None and mixraw['cross_ratio']<.99 and (not good or mixscore['cross_ratio']<min(good)[0]):return best,rows
        glob=min(good)[1] if good else 0
        return np.full(Y.shape[1],glob,int),rows
    oof=[];choices=[];oof_inc=np.zeros_like(base)
    for f,te in enumerate(folds(keys)):
        tr=[k for k in keys if k not in te]; pick,inner=choose(tr)
        pd.DataFrame(inner).to_csv(p/f'study_transfer_inner_{f}.csv',index=False)
        inc,_=predict_selected(pick,tr)
        for k in te:oof_inc[allids[k]]=inc[allids[k]]
        oof.extend(evaluate_inc(np.zeros_like(base),te,'fixed',f))
        oof.extend(row for k in te for row in _metric(A,Y,allids[k],plates,k,'raw',f))
        oof.extend(evaluate_inc(inc,te,'selected',f))
        choices.append({'fold':f,'training_materials':list(tr),'heldout_materials':list(te),'selected':choice_label(pick),'protein_candidates':{_key(candidates[i]):int((pick==i).sum()) for i in np.unique(pick)}})
    pd.DataFrame(oof).to_csv(p/'study_transfer_outer_material_cv.csv',index=False)
    (p/'study_transfer_folds.json').write_text(json.dumps(choices,indent=2))
    # Cross-fitted matrices are independent of each material's own measurements.
    ii=np.concatenate(list(allids.values()));pd.DataFrame((base+oof_inc)[ii],index=y.index[ii],columns=y.columns).to_csv(p/'study_transfer_crossfit_offsets.csv')
    score=_score(oof,'selected'); raw_score=_score(oof,'selected','raw'); audit['outer_score']=score; audit['outer_vs_raw']=raw_score
    if not _passes(score) or raw_score is None or raw_score['cross_ratio']>=.99:return finish(base,reason='Material-held-out transfer gate failed; use Fixed T0 for Study')
    pick,inner=choose(keys);pd.DataFrame(inner).to_csv(p/'study_transfer_final_tuning.csv',index=False)
    if not np.any(pick):return finish(base,reason='No full-training transfer candidate selected; use Fixed T0 for Study')
    inc,n=predict_selected(pick,keys);pd.DataFrame({"candidate":[_key(candidates[i]) for i in pick],"training_material_support":n},index=y.columns).to_csv(p/"study_transfer_protein_selection.csv",index_label="protein_id");audit.update(selected=choice_label(pick),protein_candidates={_key(candidates[i]):int((pick==i).sum()) for i in np.unique(pick)},n_proteins_with_training_support=int((n>=3).sum()),study_increment_rms_log2=float(np.sqrt(np.mean(inc[st]**2))))
    if audit['study_increment_rms_log2']<=1e-9:return finish(base,reason='Selected correction is zero; use Fixed T0 for Study')
    pd.DataFrame(inc,index=y.index,columns=y.columns).to_csv(p/'study_transfer_increment.csv')
    return finish(base+inc,accepted=True,reason='Material-held-out gate passed; refit on all repeated Study materials. Same-cohort final outputs are not held-out evidence.')
