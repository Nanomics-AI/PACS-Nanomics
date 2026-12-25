"""Unit tests for release-candidate prediction choice and blocking semantics."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from prediction_policy import choose_policy,normalized_prediction
from release_precheck import assess

class G:
    def __init__(self,x):self.x=np.asarray(x,float)
    def predict(self,t,nat):return self.x

class Tests(unittest.TestCase):
    def test_select(self):
        self.assertEqual(choose_policy([dict(mask='random',fixed_rmse=1,joint_rmse=.9),dict(mask='low',fixed_rmse=1,joint_rmse=.95)])['selected'],'joint_refit')
        self.assertEqual(choose_policy([dict(mask='random',fixed_rmse=1,joint_rmse=.8),dict(mask='low',fixed_rmse=1,joint_rmse=1.03)])['selected'],'fixed_transport')
        self.assertEqual(choose_policy([dict(mask='random',fixed_rmse=1,joint_rmse=.8)])['selected'],'fixed_transport')
        self.assertEqual(choose_policy([dict(mask='random',fixed_rmse=0,joint_rmse=.01),dict(mask='low',fixed_rmse=1,joint_rmse=.8)])['selected'],'fixed_transport')
    def test_transport(self):
        a=np.array([[2.,3.]]);b=np.array([[4.,1.]]);nat=np.array([[True,False]])
        p=normalized_prediction({'selected':'fixed_transport'},G([[5.,6.]]),a,G([[7.,8.]]),b,nat)
        np.testing.assert_array_equal(p+b,[[7.,9.]])
        np.testing.assert_array_equal(normalized_prediction({'selected':'joint_refit'},G([[5.,6.]]),a,G([[7.,8.]]),b,nat),[[7.,8.]])
    def test_block(self):
        r=assess({'completion_status':'complete','requested_mode':'joint-normalization','data':'synthetic software fixture','independent_technical_gate':False,'scientific_review':{'adaptive_masked_prediction_gate':'failed noninferiority'}})
        self.assertEqual(r['status'],'BLOCKED_FAILED_GATE');self.assertFalse(r['approved']);self.assertEqual(len(r['failed_gates']),2)
        r=assess({'completion_status':'complete','requested_mode':'normalization-only','data':'user-provided; provenance unverified','independent_technical_gate':True})
        self.assertEqual(r['status'],'BLOCKED_MISSING_EVIDENCE');self.assertFalse(r['approved'])
    def test_detection_fallback(self):
        r=assess({'completion_status':'complete','requested_mode':'joint-imputation','independent_technical_gate':True,'scientific_review':{'adaptive_masked_prediction_gate':'passed noninferiority (2% tolerance)','detection_validation':{'requested':'calibrated','used':'MAR-only'}}})
        self.assertIn('Requested calibrated detection did not pass',r['failed_gates'])
if __name__=='__main__':unittest.main(verbosity=2)
