import unittest,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from joint_gmf import ModuleGMF
from repeat_regularized_prediction import groups_from_metadata,choose,outer_gate
from repeat_prediction import repeat_proxy
MASKS=('random','low','sample-block')
class Tests(unittest.TestCase):
 def data(self):
  r=np.random.default_rng(612);n,p=18,24;g=[np.arange(i,i+3) for i in range(0,n,3)];base=15+r.normal(0,1,p)[None,:]+np.repeat(r.normal(size=(6,2)),3,axis=0)@r.normal(0,.5,(2,p));t=r.normal(0,.15,(n,p));y=base+t+r.normal(0,.3,(n,p));y[r.random(y.shape)<.12]=np.nan;Z=np.column_stack([np.ones(p),np.linspace(-1,1,p)]);Z=np.linalg.qr(Z)[0]*np.sqrt(p);return y,t,~np.isfinite(y),Z,g,base
 def fit(self,pen,groups,params=None):
  y,t,nat,Z,g,_=self.data();return ModuleGMF(2,8,False,False,1000,repeat_penalty=pen,repeat_groups=groups).fit(y,t,nat,Z,.45,params)
 def test_zero_matches(self):
  y,t,nat,Z,g,_=self.data();a=self.fit(0,None);b=self.fit(0,g);np.testing.assert_array_equal(a.mean(),b.mean());np.testing.assert_array_equal(a.trace,b.trace)
 def test_singletons_unchanged(self):
  y,t,nat,Z,g,_=self.data();a=self.fit(0,None);b=self.fit(16,[np.array([i]) for i in range(len(y))]);np.testing.assert_array_equal(a.mean(),b.mean());np.testing.assert_array_equal(a.trace,b.trace)
 def test_grad_and_latent_shrink(self):
  y,t,nat,Z,g,_=self.data();a=self.fit(0,None);b=self.fit(16,g);self.assertTrue(a.converged and b.converged);self.assertLess(b.gradcheck,1e-4)
  def rms(x):return np.sqrt(np.mean(np.concatenate([x[i]-x[i].mean(0) for i in g],axis=0)**2))
  self.assertLess(rms(b.U@b.V.T),rms(a.U@a.V.T));np.testing.assert_array_equal(t,t.copy())
 def test_mnar_gradient(self):
  y,t,nat,Z,g,_=self.data();b=self.fit(4,g,(.1,13.5,.4));self.assertTrue(b.converged);self.assertLess(b.gradcheck,1e-4);self.assertTrue(np.isfinite(b.predict(t,nat)[nat]).all())
 def test_invalid_groups(self):
  for bad in ([np.array([1,2]),np.array([2,3])],[np.array([-1,0])],[np.array([99,0])],None):
   with self.assertRaises(ValueError):self.fit(4,bad)
 def test_groups_labels_ignored(self):
  m=pd.DataFrame({'role':['study']*4+['calibration']*2,'material_id':['a','a','b','c','a','a'],'biological_group':['a','b','c','d','e','f']});a=groups_from_metadata(m);m['biological_group']='X';b=groups_from_metadata(m);self.assertEqual([v.tolist() for v in a],[[0,1],[4,5]]);self.assertEqual([v.tolist() for v in a],[v.tolist() for v in b])
 def test_selection_requires_all_masks_and_existing_blend(self):
  rows=[dict(mask=k,fixed_transport_repeat_scores={'0.0':1.,'0.75':.8},repeat_regularized_scores={'4.0':{'0.75':.9}}) for k in MASKS];legacy={'selected':'fixed_transport','repeat_weight':.75};self.assertEqual(choose(rows,legacy)['penalty'],0.)
  for row in rows:row['repeat_regularized_scores']['4.0']['0.75']=.75
  self.assertEqual(choose(rows[:2],legacy)['penalty'],0.);self.assertEqual(choose(rows,legacy)['penalty'],4.)
 def test_outer_guard(self):
  rows=[dict(mask=k,model=model,rmse=rm,repeat_penalty=4.) for k in MASKS for model,rm in [('Fixed T0',1.1),('Selected predictor',1.),('HELP-guided repeat predictor',.9),('Repeat-regularized GMF',.87)]]
  self.assertTrue(outer_gate(rows)['passed']);rows[-1]['rmse']=.95;self.assertFalse(outer_gate(rows)['passed']);rows[-1]['rmse']=.87
  for row in rows:
   if row['mask']!='random':row['repeat_penalty']=0.
  self.assertFalse(outer_gate(rows)['passed'])
if __name__=='__main__':unittest.main()
