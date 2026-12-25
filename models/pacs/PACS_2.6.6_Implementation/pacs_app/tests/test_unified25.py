import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT)]
from unified_gmf import block_mask,make_design,UnifiedGMF,technical_crossfit
class TestUnified(unittest.TestCase):
 def fixture(self,repeated=True):
    rng=np.random.default_rng(222);n=24;p=24;g=np.repeat(np.arange(8),3) if repeated else np.arange(n);plate=np.tile(['A','B','C'],8);meta=pd.DataFrame(dict(role='study',material_id=g.astype(str),plate=plate,biological_group=np.where(g<g.max()/2,'HC','S'),spike_log2=0.));meta.index=meta.index.astype(str);h=pd.DataFrame(index=meta.index);b=20+rng.normal(0,1,(g.max()+1,p));t=np.tile([-.5,0,.5],8)[:,None]*np.r_[np.ones(12),np.zeros(12)];Y=b[g]+t+rng.normal(0,.025,(n,p));return Y,t,meta,h
 def test_block(self):
    Y,_,m,_=self.fixture();Y[1,1]=np.nan;gs=[np.arange(k,k+3) for k in range(0,24,3)];ma=block_mask(Y,gs,9,.6);self.assertTrue(ma.any());self.assertFalse((ma&~np.isfinite(Y)).any())
    for g in gs:
      for j in np.flatnonzero(ma[g].any(0)):self.assertTrue(np.array_equal(ma[g,j],np.isfinite(Y[g,j])))
 def test_anchored_truth(self):
    Y,T,m,h=self.fixture();B,X,ix,gs,a,_,_=make_design(m,h,{});g=UnifiedGMF(2).fit(Y,B,X,ix,gs,a,np.zeros((Y.shape[1],0)),~np.isfinite(Y));self.assertTrue(g.converged);self.assertLess(g.gradcheck,1e-4);self.assertLess(np.mean((g.offset-T)**2),np.mean(T*T));self.assertLess(np.max(abs(g.offset[:,12:])),.1)
 def test_confounded(self):
    Y,T,m,h=self.fixture(False);m.plate=np.where(m.biological_group.eq('HC'),'A','B');B,X,ix,gs,a,_,_=make_design(m,h,{});self.assertEqual(X.shape[1],0);self.assertFalse(a)
 def test_help_without_anchors(self):
    Y,T,m,h=self.fixture(False);h=pd.DataFrame(np.random.default_rng(1).normal(size=(len(m),5)),index=m.index);B,X,ix,gs,a,audit,_=make_design(m,h,{});self.assertFalse(audit['HELP_in_design']);self.assertFalse(a)
 def test_unsupported(self):
    Y,T,m,h=self.fixture();Y[:,0]=np.nan;B,X,ix,gs,a,_,_=make_design(m,h,{});g=UnifiedGMF(2).fit(Y,B,X,ix,gs,a,np.zeros((Y.shape[1],0)),~np.isfinite(Y));self.assertTrue(np.isnan(g.predict(~np.isfinite(Y))[:,0]).all());self.assertTrue((g.offset[:,0]==0).all())
 def test_mnar_gradient(self):
    Y,T,m,h=self.fixture();Y[::3,2]=np.nan;B,X,ix,gs,a,_,_=make_design(m,h,{});g=UnifiedGMF(2,params=(.05,19.5,.5)).fit(Y,B,X,ix,gs,a,np.zeros((Y.shape[1],0)),~np.isfinite(Y));self.assertTrue(g.converged);self.assertLess(g.gradcheck,1e-4);self.assertTrue(np.isfinite(g.predict(~np.isfinite(Y))[::3,2]).all());self.assertTrue(np.all(g.predict(~np.isfinite(Y))[::3,2]<=g.fitted[::3,2]))
if __name__=='__main__':unittest.main()
