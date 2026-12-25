import unittest,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from qc_crossfit_pair_audit import sufficient_pairs,heldout_pairs,summarize
class Tests(unittest.TestCase):
 def test_exact_against_brute(self):
  r=np.random.default_rng(92);x=r.normal(14,1,(30,45));x[r.random(x.shape)<.3]=np.nan;s,n=sufficient_pairs(x);a=b=0
  for i in range(len(x)):
   for j in range(i):
    d=x[i]-x[j];ok=np.isfinite(d);a+=np.sum(d[ok]**2);b+=ok.sum()
  self.assertEqual(n,b);self.assertAlmostEqual(s,a,places=8)
 def test_only_heldout_and_same_material(self):
  x=np.array([[1,2],[2,4],[3,5],[1,1],[2,2],[999,999]],float);m=pd.DataFrame({'material_id':['a']*3+['b']*2+['a'],'plate':[1,1,2,1,2,1]});test=np.arange(6)<5;flag=np.zeros(6,bool);rows=heldout_pairs(x,m,test,1,'Raw',flag);a={(r['material_id'],r['scope']):(r['sse'],r['n']) for r in rows};self.assertEqual(a[('a','within')],(5.,2));self.assertEqual(a[('a','cross')],(15.,4));self.assertEqual(a[('b','cross')],(2.,2));x[5]*=100;self.assertEqual(rows,heldout_pairs(x,m,test,1,'Raw',flag))
 def test_no_supported_pairs(self):
  self.assertIsNone(summarize([],'HELP median')['passed'])
 def test_gate(self):
  rows=[dict(scope='cross',model='No correction',sse=100.,n=100),dict(scope='cross',model='HELP median',sse=80.,n=100)];self.assertTrue(summarize(rows,'HELP median')['passed']);rows[1]['sse']=101.;self.assertFalse(summarize(rows,'HELP median')['passed'])
if __name__=='__main__':unittest.main()
