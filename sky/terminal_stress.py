"""Compute signed tensor amplitude at future infinity with massless neutrino stress.

Requires a GNU C++ compiler, Python 3, NumPy, SciPy. The C++ module is compiled
locally. Photon stress uses instantaneous last scattering at z=1090 and
collisionless propagation subsequently. Compare --photon-decoupling -1090 for
the neutrino-only model. The independent directions represent the exact
collisionless angular propagator for an adequate quadrature.
"""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.special import roots_legendre

HERE=Path(__file__).resolve().parent
HUBBLE=67.4
OMEGA_M=0.315
TCMB=2.7255
NEFF=3.044
# rho_gamma from the blackbody energy density; CODATA SI; H0 conversion.
from scipy.constants import c, G, sigma, parsec
h0_seconds=HUBBLE*1000/(1e6*parsec)
RHOCRIT=3*h0_seconds**2/(8*np.pi*G)
OGAMMA=4*sigma*TCMB**4/(c**3*RHOCRIT)
RELATIVE_NU=(7/8)*(4/11)**(4/3)*NEFF
OMEGA_R=OGAMMA*(1+RELATIVE_NU)
FNU=RELATIVE_NU/(1+RELATIVE_NU)

def compile_solver():
    src=HERE/'terminal_stress.cpp'
    lib=HERE/'libterminal_stress.so'
    if not lib.exists() or lib.stat().st_mtime_ns<src.stat().st_mtime_ns:
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp',str(src),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).transfer_stress
    array=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,array,array]+[ctypes.c_double]*6+[ctypes.c_int,array,array]
    fn.restype=None
    return fn

def endpoint(q, photon_decoupling=1090, nu_fraction=FNU, omega_m=OMEGA_M,
             omega_r=OMEGA_R, max_N_step=.023, max_phase_step=.085, angular_boost=1):
    q=np.asarray(q,dtype=float)
    res=np.zeros_like(q)
    fn=compile_solver()
    for lo,hi in [(0,3),(3,12),(12,35),(35,65),(65,115),(115,220),(220,np.inf)]:
        use=(q>lo)&(q<=hi)
        if not np.any(use): continue
        # phase range < 4.5*q for this background. Gauss rule with n nodes
        # resolves the angular kernel through polynomial degree ~2*n.
        n_pos=max(10,int(np.ceil(angular_boost*(1.15*max(q[use])+12))))
        nod,wt=roots_legendre(2*n_pos)
        mu=np.ascontiguousarray(nod[n_pos:])
        weight=np.ascontiguousarray(wt[n_pos:]*(1-mu**2)**2/8)
        qr=np.ascontiguousarray(q[use])
        answer=np.empty_like(qr)
        fn(len(qr),qr,answer,omega_m,omega_r,nu_fraction,photon_decoupling,
           max_N_step,max_phase_step,n_pos,mu,weight)
        res[use]=answer
    res[q==0]=1
    return res

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=HERE/'stress_transfer.csv')
    ap.add_argument('--photon-decoupling',type=float,default=1090)
    ap.add_argument('--dq',type=float,default=.0125)
    ap.add_argument('--maxq',type=float,default=100)
    ap.add_argument('--quick',action='store_true')
    a=ap.parse_args()
    q=np.array([.25,1,2,5,10,20,50,100]) if a.quick else np.unique(np.r_[0,np.geomspace(.001,.5,100),np.arange(0,min(35,a.maxq)+a.dq/2,a.dq),np.arange(35,a.maxq+.025,.05)])
    h=endpoint(q,photon_decoupling=a.photon_decoupling)
    np.savetxt(a.output,np.column_stack((q,h)),delimiter=',',header='q,T_inf',comments='',fmt='%.13g')
    print('k_H0 =',HUBBLE/299792.458,'Omega_r =',OMEGA_R,'f_nu =',FNU)
    print('rows=',len(q),'q_max=',max(q),'saved',a.output,flush=True)
