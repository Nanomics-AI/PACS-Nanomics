import unittest,tempfile,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'core')]
from unified_gmf import UnifiedGMF,read_inputs,make_design
from frozen_reference import fit_reference,apply_reference,train_technical
from domain_response import domain_coefficients

class Tests(unittest.TestCase):
 def test_domain_positive_and_null(self):
    rng=np.random.default_rng(6);n=42;p=60;X=rng.normal(size=(n,2));qc=[np.arange(12)];st=[np.arange(i,i+3) for i in range(12,n,3)];B=np.zeros((n,p));B[:12]=rng.normal(size=p)
    for g in st:B[g]=rng.normal(size=p)
    cq=np.zeros((2,p));cs=np.zeros_like(cq);cq[:,:30]=.5;cs[:,:30]=1.5;T=X@cs;T[:12]=X[:12]@cq;Y=B+T+rng.normal(0,.05,(n,p));q,s,k=domain_coefficients(Y,X,qc,st)
    self.assertTrue(k[:30].all());self.assertLessEqual(k[30:].sum(),3);self.assertLess(np.mean((X[12:]@s-T[12:])**2),.1)
    q,s,k=domain_coefficients(B,X,qc,st);self.assertEqual(np.max(abs(s)),0.)
 def test_joint_projection_frozen(self):
    rng=np.random.default_rng(9);n=20;p=24;X=np.tile([[-1.],[1.]],(10,1));Y=14+X@np.ones((1,p))+.1*rng.normal(size=(n,p));B=np.ones((n,1));gs=[np.array([i]) for i in range(n)];nat=np.zeros_like(Y,bool);Z=np.zeros((p,0));g=UnifiedGMF(0).fit(Y,B,X,np.arange(n),gs,False,Z,nat);gg=UnifiedGMF(2).fit(Y,B,X,np.arange(n),gs,False,Z,nat,frozen_offset=g.offset);np.testing.assert_array_equal(g.offset,gg.offset);np.testing.assert_allclose(X.T@gg.U,0,atol=1e-8)
 def test_frozen_actual(self):
    root=ROOT.parent;d=root/'QA/inputs/DYF8';c,y,h,m,Z,f=read_inputs(d);st=m.role.eq('study');test=m.loc[st,'material_id'].iloc[0];tr=~m.material_id.eq(test);runs=m.index[~tr];self.assertGreaterEqual(len(runs),2)
    def write(path,Y,M,H):
       path.mkdir();Y.to_csv(path/'protein.csv');H.to_csv(path/'help.csv');M.rename_axis('run_id').to_csv(path/'metadata.csv');(path/'input_settings.json').write_text(json.dumps(dict(protein_scale='log2',protein_orientation='run-by-protein',help_scale='log2',help_orientation='run-by-protein',help_spike_mode='fixed')))
    with tempfile.TemporaryDirectory() as td:
       t=Path(td);write(t/'tr',y.loc[tr],m.loc[tr],h.loc[tr]);fit_reference(t/'tr',t/'ref',2);first=runs[0];second=runs[1];Y=y.loc[[first,second]].copy();Y.iloc[0,0]=np.nan;M=m.loc[[first,second]].copy();M.loc[second,'material_id']='new_test_id';write(t/'both',Y,M,h.loc[[first,second]]);write(t/'one',Y.iloc[[0]],M.iloc[[0]],h.loc[[first]]);apply_reference(t/'both',t/'ref',t/'b');apply_reference(t/'one',t/'ref',t/'a');
       for name in ['normalized_observed','normalized_imputed','technical_offsets']:
          a=pd.read_csv(t/'a'/f'{name}.csv',index_col=0);b=pd.read_csv(t/'b'/f'{name}.csv',index_col=0);np.testing.assert_array_equal(a.to_numpy()[0],b.to_numpy()[0])
       M=M.iloc[[0]].copy();M['biological_group']='arbitrary_new_label';write(t/'labels',Y.iloc[[0]],M,h.loc[[first]]);apply_reference(t/'labels',t/'ref',t/'l');np.testing.assert_array_equal(pd.read_csv(t/'a/normalized_imputed.csv',index_col=0),pd.read_csv(t/'l/normalized_imputed.csv',index_col=0))
       M['plate']='unseen';write(t/'unseen',Y.iloc[[0]],M,h.loc[[first]]);apply_reference(t/'unseen',t/'ref',t/'u');u=pd.read_csv(t/'u/technical_offsets.csv',index_col=0);self.assertEqual(np.max(abs(u.to_numpy())),0.);self.assertFalse(pd.read_csv(t/'u/support.csv',index_col=0).prediction_support.iloc[0]);
       with (t/'ref/reference.npz').open('ab') as f:f.write(b'corrupt')
       with self.assertRaises(ValueError):apply_reference(t/'one',t/'ref',t/'corrupt')
if __name__=='__main__':unittest.main()
