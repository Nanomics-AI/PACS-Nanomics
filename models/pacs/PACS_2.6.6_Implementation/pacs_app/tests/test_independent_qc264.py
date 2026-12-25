import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from routine import fit_response
from independent_qc_policy import independent_qc_policy
from test_anchored261 import fixture
class Tests(unittest.TestCase):
 def test_positive(self):
  y,h,m,q,b=fixture(rep=4);o,a,rr=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);self.assertTrue(a['accepted'],a);self.assertTrue(a['materials']['pooled']['nested']);np.testing.assert_array_equal(o[~q],b[~q]);self.assertTrue(rr)
 def test_null(self):
  y,h,m,q,b=fixture(rep=4,signal=False);o,a,_=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(o,b)
 def test_two_rep_prespecified(self):
  y,h,m,q,b=fixture(rep=2);o,a,_=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['materials']['pooled']['nested']);self.assertEqual(a['materials']['pooled']['outer_choices'],['joint64']*2);np.testing.assert_array_equal(o[~q],b[~q])
 def test_holdout_and_label_blind(self):
  y,h,m,q,b=fixture(rep=4);o,a,_=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);y.loc[~q]*=10;m['biological_group']='changed';v,c,_=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);np.testing.assert_array_equal(o,v);self.assertEqual(a,c)
 def test_no_mixed_materials(self):
  y,h,m,q,b=fixture();m.loc[m.index[:6],'material_id']='other';o,a,_=independent_qc_policy(y,h,m,q,'No correction',b,b,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(o,b)
 def test_unseen_plate_help_only(self):
  y,h,m,q,b=fixture(rep=1);tr=q.copy();tr[0]=False
  a,f=fit_response(y,h,m,tr,'HELP multidimensional');o,g=fit_response(y,h,m,tr,'HELP multidimensional',allow_unseen_help=True);self.assertTrue(f[0]);self.assertFalse(g[0]);self.assertTrue(np.isfinite(o).all())
  with self.assertRaises(ValueError):fit_response(y,h,m,tr,'HELP + plate',allow_unseen_help=True)
 def test_accepted_prior_preserved(self):
  y,h,m,q,b=fixture();z=b.copy();z[q]=.3;o,a,_=independent_qc_policy(y,h,m,q,'No correction',b,z,fit_response);self.assertFalse(a['accepted']);np.testing.assert_array_equal(o,z)
 def test_noise_penalty_training_only(self):
  y,h,m,q,b=fixture(rep=4);tr=q.copy();tr[0]=False
  a,f=fit_response(y,h,m,tr,'HELP + plate',ridge=32,plate_ridge=64,noise_weighted=True);y.loc[~tr]*=50;v,g=fit_response(y,h,m,tr,'HELP + plate',ridge=32,plate_ridge=64,noise_weighted=True);np.testing.assert_array_equal(a,v);np.testing.assert_array_equal(f,g)
if __name__=='__main__':unittest.main()
