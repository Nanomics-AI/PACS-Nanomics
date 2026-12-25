"""Synthetic true repeated-material tests. No actual patient measurements."""
from pathlib import Path
import sys,tempfile,json,unittest
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'core'))
from routine import fit_response
from study_transfer import transfer

def fixture(seed=20261221,kind='transfer',p=60):
    r=np.random.default_rng(seed);nq=15;nm=14;ns=nm*3+12; n=nq+ns
    ids=[f'R{i:03}' for i in range(n)]; cols=[f'P{i:03}' for i in range(p)]
    plate=np.r_[np.repeat(['1','2','3'],5),np.tile(['1','2','3'],nm+4)]; pi=np.array([int(k)-1 for k in plate]);
    mats=['POOL']*nq+[f'D{i:02}' for i in range(nm) for _ in range(3)]+[f'S{i:02}' for i in range(12)]
    group=['']*nq+['HC' if i<7 else 'S' for i in range(nm) for _ in range(3)]+['HC','S']*6
    m=pd.DataFrame(dict(role=['calibration']*nq+['study']*ns,material_id=mats,plate=plate,biological_group=group,spike_log2=0.),index=ids)
    x=np.r_[np.tile(np.linspace(-1,1,5),3),r.uniform(-.65,.65,ns)]; h=pd.DataFrame(24+x[:,None]+np.zeros((n,6)),index=ids,columns=[f'H{i}' for i in range(6)])
    b=r.normal(0,.6,p); base=21+r.normal(0,1,p); truth=np.zeros((n,p));
    for mat in set(mats):
        mask=m.material_id.eq(mat).to_numpy();truth[mask]=base+(0 if mat=='POOL' else r.normal(0,.3,p))+(np.array(group)[mask][0]=='S')*np.r_[np.full(p//3,.8),np.zeros(p-p//3)]
    # first third is biology-only (no tech); remaining proteins have shared technical effects
    b[:p//3]=0.; plate_coef=np.array([-.25,0,.25])[:,None]*np.r_[np.zeros(p//3),np.ones(p-p//3)][None,:]
    T=x[:,None]*b+plate_coef[pi];
    if kind=='transfer':T[nq:]+=x[nq:,None]*np.r_[np.zeros(p//3),np.full(p-p//3,1.0)]+np.array([-.40,0,.40])[pi[nq:],None]*np.r_[np.zeros(p//3),np.ones(p-p//3)]
    elif kind=='null':T[:]=0
    elif kind=='random':T[nq:]+=r.normal(0,.3,(ns,p))
    Y=truth+T+r.normal(0,.055,(n,p));Y[r.random(Y.shape)<.05]=np.nan
    return pd.DataFrame(Y,index=ids,columns=cols),h,m,truth,T

def run_case(kind,folder):
    y,h,m,B,T=fixture(kind=kind);qc=m.role.eq('calibration');st=m.role.eq('study');base,_=fit_response(y,h,m,qc,'HELP + plate');out,a=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,folder)
    # exact OOF comparisons on same materials; final truth metric is simulation-only.
    ok=np.isfinite(y.to_numpy()); ix=st.to_numpy()[:,None]&ok
    def rms(a,mask):return float(np.sqrt(np.mean(a[mask]**2)))
    raw=y.to_numpy(); off0=base; off=out; biology=np.zeros_like(ok);biology[:,:y.shape[1]//3]=True
    result={'case':kind,'accepted':a['accepted'],'outer_score':a.get('outer_score'),'raw_truth_rmse':rms(raw-B,ix),'fixed_truth_rmse':rms(raw-off0-B,ix),'new_truth_rmse':rms(raw-off-B,ix),'fixed_offtarget_rms':rms(off0,ix&biology),'new_offtarget_rms':rms(off,ix&biology),'unchanged_qc':bool(np.array_equal(out[qc],base[qc]))}
    return result,(y,h,m,B,T)

class Tests(unittest.TestCase):
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as d:
            r,_=run_case('transfer',Path(d));print(r);self.assertTrue(r['accepted']);self.assertLess(r['new_truth_rmse'],r['fixed_truth_rmse']);self.assertTrue(r['unchanged_qc'])
    def test_null(self):
        with tempfile.TemporaryDirectory() as d:
            r,_=run_case('null',Path(d));print(r);self.assertFalse(r['accepted']);self.assertEqual(r['new_truth_rmse'],r['fixed_truth_rmse'])
    def test_singletons(self):
        y,h,m,_,_=fixture();st=m.role.eq('study');qc=~st;m.loc[st,'material_id']=m.index[st];base,_=fit_response(y,h,m,qc,'HELP + plate')
        with tempfile.TemporaryDirectory() as d:
            out,a=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,Path(d));self.assertFalse(a['attempted']);np.testing.assert_array_equal(out,base)
    def test_fold_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);r,(y,h,m,_,_)=run_case('transfer',d/'a');fold=json.loads((d/'a'/'study_transfer_folds.json').read_text())[0];ids=m.index[m.material_id.isin(fold['heldout_materials'])];qc=m.role.eq('calibration');st=~qc;base,_=fit_response(y,h,m,qc,'HELP + plate');y.loc[ids]+=np.arange(len(ids))[:,None]*3.
            transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,d/'b')
            a=pd.read_csv(d/'a'/'study_transfer_crossfit_offsets.csv',index_col=0);b=pd.read_csv(d/'b'/'study_transfer_crossfit_offsets.csv',index_col=0);np.testing.assert_allclose(a.loc[ids],b.loc[ids],atol=1e-12,rtol=0)
if __name__=='__main__':unittest.main(verbosity=2)
