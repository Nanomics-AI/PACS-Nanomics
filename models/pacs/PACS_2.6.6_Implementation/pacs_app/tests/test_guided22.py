import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT/'tests')]
from help_guided_repeat import guided_predict,guided_repeat,help_projector
from repeat_prediction import repeat_proxy,choose_blend,outer_blend_gate
from test_study_transfer import fixture
from routine import fit_response
from study_transfer import transfer
from repeat_latent import repeat_latent
from hybrid_repeat import hybrid_repeat
from benchmark_hybrid21 import simulate

def linked(seed):
    r=np.random.default_rng(seed);y,h,m,B,T=fixture(seed=seed,kind='null',p=120);st=m.role.eq('study').to_numpy();q=~st
    X=r.normal(size=(len(y),3));X[q]*=.7;H=X@r.normal(size=(3,12))*.22+r.normal(0,.02,(len(y),12));h=pd.DataFrame(24+H,index=y.index,columns=[f'H{i}' for i in range(12)])
    L=r.normal(0,.17,(3,120));L[:,:40]=0;T=X@L;T[q]*=.4
    for _,g in m.loc[st].groupby('material_id'):
        ix=m.index.get_indexer(g.index)
        if len(ix)>1:T[ix]-=T[ix].mean(0)
    noise=r.normal(0,.18,(len(y),120));noise[q]*=.4;y=pd.DataFrame(np.where(y.notna(),B+T+noise,np.nan),index=y.index,columns=y.columns)
    return y,h,m,B,T

def benchmark(name,folder):
    folder.mkdir(parents=True,exist_ok=True)
    y,h,m,B,T=linked(414) if name=='linked' else simulate(20261221,'null' if name=='null' else 'mixed');qc=m.role.eq('calibration');st=~qc;base,_=fit_response(y,h,m,qc,'HELP + plate');prior,ta=transfer(y,h,m,qc,st,'HELP + plate',base,fit_response,183,folder);prior,la=repeat_latent(y,m,base,prior,ta,folder,183);hy,ha=hybrid_repeat(y,h,m,qc,base,prior,fit_response,183,folder/'hybrid',ta,la);out,a=guided_repeat(y,h,m,qc,base,hy,fit_response,183,folder/'guided',ta,la,ha)
    Y=y.to_numpy();ok=np.isfinite(Y)&st.to_numpy()[:,None];bio=m.biological_group.to_numpy();rep=m.material_id.map(m.material_id.value_counts()).gt(1).to_numpy()&st.to_numpy();q=qc.to_numpy();rows=[]
    def rms(v,w):return float(np.sqrt(np.mean(v[w]**2)))
    for model,off in [('Raw',np.zeros_like(base)),('Fixed',base),('2.0',prior),('2.1',hy),('2.2',out)]:
        C=Y-off;group_fc=np.nanmean(C[bio=='S'],0)-np.nanmean(C[bio=='HC'],0);bt=np.nanmean(np.where(np.isfinite(Y),B,np.nan)[bio=='S'],0)-np.nanmean(np.where(np.isfinite(Y),B,np.nan)[bio=='HC'],0)
        rows.append(dict(case=name,model=model,abundance_RMSE=rms(C-B,ok),technical_RMSE=rms(off-T,ok),FC_RMSE=float(np.sqrt(np.mean((group_fc-bt)**2))),offtarget_RMSE=rms(off,ok&(np.arange(Y.shape[1])[None,:]<40)),QC_RMSE=rms(C-B,np.isfinite(Y)&q[:,None])))
    pd.DataFrame(rows).to_csv(folder/'truth_metrics.csv',index=False);print(name,a,flush=True);print(pd.DataFrame(rows).to_string(index=False),flush=True)
    np.testing.assert_array_equal(out[q],prior[q]);np.testing.assert_array_equal(out[st.to_numpy()&~rep],prior[st.to_numpy()&~rep]);return a

class Tests(unittest.TestCase):
    def test_guided_score_protein_isolation_and_HELP(self):
        rng=np.random.default_rng(17);n=3;p=100;k=2;L=np.linalg.qr(rng.normal(size=(p,k)))[0];eligible=np.ones(p,bool);H=rng.normal(size=(n,3));H-=H.mean(0);coef=rng.normal(size=(3,k));R=H@coef@L.T;pf=np.arange(p)%5
        pred=guided_predict(R,L,eligible,pf,k,H,coef,.6);rr=R.copy();rr[:,pf==0]+=rng.normal(0,5,(n,(pf==0).sum()));pred2=guided_predict(rr,L,eligible,pf,k,H,coef,.6);np.testing.assert_allclose(pred[:,pf==0],pred2[:,pf==0]);self.assertGreater(np.max(np.abs(pred-guided_predict(R,L,eligible,pf,k,H*0,coef,.6))),1e-3);np.testing.assert_allclose(pred.mean(0),0,atol=1e-12)
    def test_projected_prior_does_not_shrink_unsupported_axis(self):
        B=np.array([[2.,0.,0.],[1.,0.,0.]]);P=help_projector(B);np.testing.assert_allclose(P,np.diag([1.,0.,0.]));np.testing.assert_allclose(P@np.array([0.,1.,0.]),0.)
    def test_outer_guard(self):
        rows=[dict(mask=lab,model=mod,rmse=value) for lab,base,new in [('random',.575,.615),('low',.854,.830)] for mod,value in [('Selected predictor',base),('HELP-guided repeat predictor',new)]];self.assertFalse(outer_blend_gate(rows)['passed'])
    def test_repeat_proxy_no_target_leak(self):
        Y=np.array([[10.,20.],[13.,np.nan],[40.,50.]]);T=np.array([[1.,2.],[4.,3.],[0.,0.]]);m=pd.DataFrame({'material_id':['a','a','b'],'biological_group':['HC','HC','S']});p=repeat_proxy(Y,T,m);self.assertEqual(p[1,1],21.);self.assertEqual(p[0,0],10.);Y[0,0]+=100;self.assertEqual(repeat_proxy(Y,T,m)[0,0],10.);self.assertTrue(np.isnan(p[2]).all())
    def test_repeat_policy(self):
        rows=[dict(mask=k,fixed_transport_repeat_scores={'0.0':1.,'0.25':.8,'0.5':.7,'0.75':1.1,'1.0':1.2}) for k in ('random','low')];self.assertEqual(choose_blend(rows,{'selected':'fixed_transport'})['repeat_weight'],.5)
        rows[1]['fixed_transport_repeat_scores']['0.5']=1.5;self.assertEqual(choose_blend(rows,{'selected':'fixed_transport'})['repeat_weight'],.25)
if __name__=='__main__':
    if len(sys.argv)>1:benchmark(sys.argv[1],ROOT/'QA_2_2'/sys.argv[1])
    else:unittest.main(verbosity=2)
