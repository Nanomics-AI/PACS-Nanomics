import unittest,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'core'),str(ROOT/'tools')]
from lopo_repeat import exact_lopo,masked_loadings,run_candidate
from prepare_dyf_suchuang import prepare_map,find_sheet
from test_repeat_latent import latent_fixture
class TestLopo(unittest.TestCase):
 def test_exact_against_bruteforce(self):
  rng=np.random.default_rng(101);R=rng.normal(size=(3,50));R[0,4]=np.nan;L=np.linalg.qr(rng.normal(size=(50,4)))[0];e=np.ones(50,bool);P,s=exact_lopo(R,L,e,4);Q=np.zeros_like(R);ok=np.isfinite(R)
  for i in range(3):
   for p in range(50):
    a=ok[i].copy();a[p]=False;V=L[a];Q[i,p]=L[p]@np.linalg.solve(V.T@V+.1*np.eye(4),V.T@R[i,a])
  Q-=np.sum(np.where(ok,Q,0),axis=0)/ok.sum(0);np.testing.assert_allclose(P,Q,atol=1e-12,rtol=0);self.assertTrue(s.all())
 def test_target_isolation(self):
  rng=np.random.default_rng(22);R=rng.normal(size=(3,50));L=np.linalg.qr(rng.normal(size=(50,4)))[0];e=np.ones(50,bool);a,_=exact_lopo(R,L,e,4);R[:,7]+=np.array([5,-8,3]);b,_=exact_lopo(R,L,e,4);np.testing.assert_allclose(a[:,7],b[:,7],atol=1e-12,rtol=0)
 def test_group_support(self):
  r=np.random.default_rng(2);R=r.normal(size=(3,50));R[0,10:]=np.nan;L=np.linalg.qr(r.normal(size=(50,4)))[0];a,s=exact_lopo(R,L,np.ones(50,bool),4);self.assertFalse(s[:10].any());np.testing.assert_array_equal(a[:,:10],0)
 def test_masked_loadings(self):
  r=np.random.default_rng(7);A={str(k):r.normal(size=(3,30)) for k in range(6)};A['0'][0,::2]=np.nan;g={k:np.arange(3) for k in A};L,e=masked_loadings(A,g,list(A),4);self.assertTrue(np.isfinite(L).all());np.testing.assert_allclose(L.T@L,np.eye(4),atol=1e-10)
 def test_research_only(self):
  y,h,m,B,T=latent_fixture('latent');base=np.zeros_like(T)
  with tempfile.TemporaryDirectory() as d:
   off,a=run_candidate(y,m,base,base,d);self.assertTrue(a['research_only']);self.assertFalse(a['accepted']);np.testing.assert_array_equal(off,base)
class TestCohortMap(unittest.TestCase):
 def test_dyf_verified(self):
  v=pd.read_csv(ROOT/'templates/dyf_verified_material_map.csv',dtype=str);m=pd.DataFrame(dict(sample_id=v.run_id,plate=v.plate,group=v.role.map({'study':'sample','calibration':'QC'}),condition=''));a,mp=prepare_map(m,'dyf','QC');self.assertEqual(a.original_biological_sample.nunique(),21);self.assertEqual(mp['sample']['role'],'study');m.loc[0,'plate']='9';self.assertRaises(ValueError,prepare_map,m,'dyf','QC')
 def test_suchuang_separate(self):
  rows=[]
  for p in range(1,17):
   for k,n in [('QC',2),('LM-QC',1),('Internal-QC',2),('sample',2),('Blank',int(p!=8))]:
    for z in range(n):rows.append(dict(sample_id=f'P{p}_{k}_{z}',plate=str(p),group=k,condition=''))
  m=pd.DataFrame(rows)
  for ref in ['QC','LM-QC']:
   a,mp=prepare_map(m,'suchuang',ref);self.assertEqual(a.loc[a.group.eq('sample'),'original_biological_sample'].nunique(),32);self.assertEqual(mp['LM-QC' if ref=='QC' else 'QC']['role'],'exclude');self.assertEqual(a.loc[a.group.eq(ref),'original_biological_sample'].nunique(),1)
 def test_find_sheet(self):
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'x.xlsx'
   with pd.ExcelWriter(f,engine='openpyxl') as w:
    pd.DataFrame({'unrelated':[1]}).to_excel(w,sheet_name='intro',index=False);pd.DataFrame({'a':[1],'b':[2]}).to_excel(w,sheet_name='real',index=False)
   self.assertEqual(find_sheet(f,['a','b']),'real');self.assertRaises(ValueError,find_sheet,f,['missing'])
if __name__=='__main__':unittest.main()
