"""Check the instantaneous photon stress model against polarized Thomson transfer.

Uses CAMB's ionization history through today and a constant free electron
fraction in the future (so opacity scales as a^-2). Before z=2500, uses the
leading tight-coupling photon quadrupole, proportional to h'/opacity.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre
import camb
from terminal_stress import OMEGA_R, OMEGA_M, FNU, HUBBLE, endpoint

def opacity_history():
    p=camb.CAMBparams()
    p.set_cosmology(H0=HUBBLE,ombh2=.0224,omch2=OMEGA_M*.674**2-.0224,
                    mnu=0,nnu=3.044,tau=.054,TCMB=2.7255,YHe=.2454)
    b=camb.get_background(p)
    z=np.expm1(np.linspace(0,np.log(1+6000),16001))
    opacity=b.get_background_redshift_evolution(z,['opacity'])['opacity']
    opacity=np.maximum(opacity,1.e-30)
    return -np.log1p(z[::-1]),np.log(opacity[::-1])

def tensor(q,table,start_z=2500):
    ntab,ltab=table
    kinv=299792.458/HUBBLE
    npos=int(1.18*q)+14
    glmu,glweight=roots_legendre(2*npos)
    mu=glmu[npos:]
    w=glweight[npos:]
    km=w*(1-mu**2)**2/8
    kp=w*(1+mu**2)**2/8
    N0, N1, N2=-20.5,-np.log1p(start_z),12.
    def bkg(n):
        a=np.exp(n)
        e2r=OMEGA_R/a**4
        e2m=OMEGA_M/a**3
        e2=e2r+e2m+1-OMEGA_M-OMEGA_R
        ac=1/(a*np.sqrt(e2))
        if n<ntab[0]:
            logkap=ltab[0]-2*(n-ntab[0])
        elif n>0:
            logkap=ltab[-1]-2*n
        else:
            logkap=np.interp(n,ntab,ltab)
        return (3-(4*e2r+3*e2m)/(2*e2), e2r/e2, q*ac,
                np.exp(logkap)*kinv*ac)
    def early(n,y):
        h,v=y[:2]
        dnu=y[2:]
        damp,fr,ph,kap=bkg(n)
        qphot=4*v/(45*kap)
        mem=FNU*(km@dnu.real)+(1-FNU)*qphot
        return np.r_[v,-damp*v-ph**2*h-24*fr*mem,v+1j*ph*mu*dnu]
    x0=q*np.exp(N0)/np.sqrt(OMEGA_R)
    dy=-x0*x0/(6+8*FNU/5)
    yinit=np.r_[1+dy,2*dy,np.full(npos,dy,dtype=complex)]
    args={'method':'DOP853','rtol':2e-9,'atol':2e-12}
    a=solve_ivp(early,(N0,N1),yinit,t_eval=[N1],**args)
    if not a.success: raise RuntimeError(a.message)
    zpre=a.y[:,-1]; xi0=np.full(npos,zpre[1]/bkg(N1)[3])
    zfull=np.r_[zpre,xi0,-xi0/3]
    def late(n,y):
        h,v=y[:2]
        dnu,xi,pol=y[2:].reshape(3,npos)
        damp,fr,ph,kap=bkg(n)
        src=3*(kp@pol.real-.5*(km@xi.real))
        mem=FNU*(km@dnu.real)+(1-FNU)*(km@(xi-pol).real)
        wave=1j*ph*mu
        return np.r_[v,-damp*v-ph**2*h-24*fr*mem,
                     v+wave*dnu,v+(wave-kap)*xi,kap*src+(wave-kap)*pol]
    b=solve_ivp(late,(N1,N2),zfull,t_eval=[N2],**args)
    if not b.success: raise RuntimeError(b.message)
    return (b.y[0,-1]+.5*b.y[1,-1]).real

def main():
    q=np.array([.25,1,2,5,10,20,50,100.])
    table=opacity_history()
    dist=endpoint(q)
    opac=np.array([tensor(v,table) for v in q])
    alt=np.array([tensor(v,table,3500) for v in q[:5]])
    # The first few transfer zeros have the sharpest passbands at strong coupling.
    crosses=[(1.2,1.4),(1.9,2.2),(2.7,2.9),(3.4,3.65),(4.1,4.4),
             (4.8,5.1),(5.6,5.8),(6.3,6.6),(7.0,7.3),(7.7,8.0)]
    roots=[brentq(lambda v:endpoint(np.array([v]))[0],low,high) for low,high in crosses]
    root_T=[tensor(v,table) for v in roots]
    print(json.dumps({'camb_version':camb.__version__,'q':q.tolist(),'T_instantaneous':dist.tolist(),
          'T_Thomson':opac.tolist(),'roots_sudden':roots,'T_Thomson_at_sudden_roots':root_T,'max_abs_difference':float(np.max(abs(opac-dist))),
          'max_change_higher_tight_coupling_start_first_five':float(max(abs(alt-opac[:5])))},indent=2))

if __name__=='__main__': main()
