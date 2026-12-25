import numpy as np
from scipy.optimize import minimize_scalar
from probabilistic_gmf import detection_loss

def shift_fit(par,ref):
 q,c,w=par;return minimize_scalar(lambda a:detection_loss((q,c+a,w),ref)+10*a*a/np.isfinite(ref[0]).sum(),bounds=(-1.5,1.5),method='bounded').x
