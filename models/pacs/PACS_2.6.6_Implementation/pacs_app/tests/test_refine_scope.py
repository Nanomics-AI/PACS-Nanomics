"""Regression tests for unchanged default fallback, atomic rollback, and reuse.
Mocks are deliberately restricted to selection outcomes; tests exercise real orchestration.
"""
import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
import routine_joint as r
class GMF:
    av=False;mp=0.;converged=True
    def mean(self):return np.zeros((3,2))
class Scope(unittest.TestCase):
    def run_case(self,attempted=True,accepted=False,fail=False,base_only=False):
        m=pd.DataFrame(dict(role=['calibration','calibration','study','study','study'],material_id=['QC','QC','D','D','S'],plate=['1','2','1','2','2'],biological_group=['QC','QC','A','A','B']))
        y=pd.DataFrame(np.arange(10).reshape(5,2).astype(float));h=y.copy();qc=m.role.eq('calibration').to_numpy();st=m.role.eq('study');base=np.zeros_like(y);old=np.full_like(y,.2);g0=GMF();g1=GMF();g2=GMF()
        if base_only:old[st]=base[st]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            def transfer(*args):
                pd.DataFrame({'material_id':['D','D'],'model':['fixed','selected']}).to_csv(p/'study_transfer_outer_material_cv.csv',index=False)
                return (np.ones_like(base) if accepted else base),dict(attempted=attempted,accepted=accepted,reason='test transfer')
            def latent(y,m,base,combined,*args):return combined,dict(attempted=False,accepted=False,reason='no latent')
            with patch.object(r,'_refine_qc',return_value=(g1,old,{'accepted':True,'reason':'QC'})),patch('study_transfer.transfer',side_effect=transfer),patch('repeat_latent.repeat_latent',side_effect=latent),patch.object(r,'ModuleGMF') as fit:
                if fail:fit.return_value.fit.side_effect=RuntimeError('forced failure')
                else:fit.return_value.fit.return_value=g2
                g,off,au=r.refine(y,h,m,qc,np.array([0,1,-1,-1,-1]),st,'HELP + plate',1,np.zeros((2,0)),None,np.ones(2),g0,base,None,p,183)
                return off,au,fit.call_count,g,g0,g1,old,base
    def test_reject_scope(self):
        off,au,c,*_=self.run_case();np.testing.assert_allclose(off[:2],.2);np.testing.assert_allclose(off[2:4],0.);np.testing.assert_allclose(off[4],0.);self.assertEqual(c,0)
    def test_reject_same_offsets_reuse(self):
        off,au,c,g,g0,g1,old,base=self.run_case(base_only=True);np.testing.assert_array_equal(off,old);self.assertEqual(c,0);self.assertIs(g,g1);self.assertTrue(au['study_gmf_refit_reused'])
    def test_atomic_rollback(self):
        off,au,c,g,g0,g1,old,base=self.run_case(accepted=True,fail=True);np.testing.assert_array_equal(off,old);self.assertIs(g,g1);self.assertFalse(au['study_transfer']['accepted']);self.assertEqual(c,1)
    def test_accepted_scope(self):
        off,au,c,*_=self.run_case(accepted=True);np.testing.assert_allclose(off[:2],.2);np.testing.assert_allclose(off[2:],1.);self.assertTrue(au['study_transfer']['accepted']);self.assertEqual(c,1)
    def test_not_attempted(self):
        off,au,c,g,g0,g1,old,base=self.run_case(attempted=False);np.testing.assert_array_equal(off,old);self.assertEqual(c,0);self.assertIs(g,g1)
if __name__=='__main__':unittest.main(verbosity=2)
