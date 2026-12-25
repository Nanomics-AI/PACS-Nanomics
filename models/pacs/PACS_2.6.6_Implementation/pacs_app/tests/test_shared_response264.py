import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from shared_response_prior import posterior,abundance_bins,_suff
class Tests(unittest.TestCase):
 def test_no_sharing_matches_ridge(self):
  r=np.random.default_rng(4);Y=r.normal(size=(10,12));X=r.normal(size=(10,3));G,b,n=_suff(Y,X,np.arange(10));b0=posterior(G,b,n,np.zeros(12,int),16,0);np.testing.assert_allclose(b0,np.linalg.solve(G+16*np.eye(3),(b[...,None]))[...,0])
 def test_leave_target_prior(self):
  G=np.broadcast_to(np.eye(2),(5,2,2)).copy();b=np.ones((5,2));n=np.full(5,6);bins=np.zeros(5,int);x=posterior(G,b,n,bins,8,1);b[0]+=10;v=posterior(G,b,n,bins,8,1);np.testing.assert_allclose(v[0]-x[0],np.full(2,10/9));self.assertGreater(v[1,0],x[1,0])
 def test_no_contrast_no_transfer(self):
  G=np.broadcast_to(np.eye(2),(5,2,2)).copy();b=np.ones((5,2));n=np.full(5,6);n[0]=1;x=posterior(G,b,n,np.zeros(5,int),8,1);np.testing.assert_array_equal(x[0],0)
 def test_train_only_abundance(self):
  r=np.random.default_rng(4);Y=r.normal(size=(10,12));v=abundance_bins(Y,np.arange(5));Y[5:]*=100;np.testing.assert_array_equal(v,abundance_bins(Y,np.arange(5)))
if __name__=='__main__':unittest.main()
