"""Choose one admissible smooth turnover per interval for pure tensor T/E/B.

Interpolation is used only to *select* a simple competitor. The separate
enclose.py recalculates the selected spectra with the full quadrature.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from enclose import project_many

HERE = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sky",type=Path,required=True)
    parser.add_argument("--angular",type=Path,default=Path("angular_all.npz"))
    args=parser.parse_args()
    data=np.load(args.angular)
    nu=(2*data['ell']+1).astype(float)
    inputs=np.loadtxt(HERE/'trial_knees.csv',delimiter=',',skiprows=1)
    grid = np.r_[inputs[:,0],inputs[-1,1]]
    log_knee = np.linspace(np.log(.1),np.log(25.),321)
    alt, tried = project_many(data,args.sky/'stress_transfer.csv',grid,np.exp(log_knee))
    candidate = CubicSpline(log_knee,tried,axis=0)
    knees=[]
    for i,(_,_,qc) in enumerate(inputs):
        A = (alt[i]+alt[i+1])/2.
        def distance(logq):
            B = candidate(logq)
            # KL of a 2x2 Gaussian block via trace and determinant, plus B power.
            detB = B[:,0]*B[:,1] - B[:,3]**2
            detA = A[:,0]*A[:,1] - A[:,3]**2
            tr = (B[:,1]*A[:,0] + B[:,0]*A[:,1] - 2*B[:,3]*A[:,3]) / detB
            bb = A[:,2]/B[:,2]
            return .5*nu @ (tr - 2 - np.log(detA/detB) + bb - 1 - np.log(bb))
        fit = minimize_scalar(distance,method="bounded",bounds=np.log([qc*.85,qc*1.15]),
                              options={'xatol':1.e-9})
        knees.append(np.exp(fit.x))
    np.savetxt(HERE/'tensor_knees.csv',np.column_stack([inputs[:,:2],knees]),
               delimiter=",",comments="",fmt="%.17g",header="alpha_low,alpha_high,qc")


if __name__ == '__main__':
    main()
