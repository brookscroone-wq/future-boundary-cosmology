"""Independent transfer-function checks; run python validate_stress.py > stress_checks.json."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre
from terminal_stress import endpoint, OMEGA_R, FNU

def radiation_solution(phase, fraction=.40523):
    """Independent DOP853 integration in u=kη in a radiation-only cosmology."""
    nodes, weights = roots_legendre(256)
    mu = nodes[128:]
    kw = (1-mu**2)**2*weights[128:]/8
    u0=1e-4
    offset=-(u0**2)/(6+8*fraction/5)
    state=np.r_[1+offset,2*offset/u0,np.full(len(mu),offset),np.zeros_like(mu)]
    def rate(u,z):
        r,i=np.split(z[2:],2)
        dh=z[1]
        return np.r_[dh,-2*dh/u-z[0]-24*fraction*(kw@r)/u**2,dh-mu*i,mu*r]
    samples=solve_ivp(rate,(u0,phase[-1]),state,method='DOP853',t_eval=phase,
                      rtol=1e-10,atol=4e-13)
    if not samples.success: raise RuntimeError(samples.message)
    h,hprime=samples.y[:2]
    # h=(A/u) sin(u+delta), so extract envelope without choosing a phase.
    return np.hypot(phase*h,h+phase*hprime)

def main():
    q=np.array([.25,1,2,5,10,20,50,100.])
    base=endpoint(q)
    smallstep=endpoint(q,max_N_step=.0115,max_phase_step=.0425,angular_boost=1.3)
    nu=endpoint(q,photon_decoupling=-1090)
    no=endpoint(q,photon_decoupling=-1090,nu_fraction=0)
    shift=max(np.max(abs(endpoint(q,photon_decoupling=z)-base)) for z in (990,1190))
    u=np.array([100.,150.,200.,250.])
    waves=radiation_solution(u)
    if abs(waves[-1]-.8026)>.0015: raise ArithmeticError('Radiation-era envelope check failed')
    tail_q=np.arange(100,201,.25)
    tail=endpoint(tail_q)
    max_abs=float(max(abs(tail)))
    print(json.dumps({'Omega_r':OMEGA_R,'f_nu':FNU,'q':q.tolist(),
          'T_instantaneous_photons_and_neutrinos':base.tolist(),'T_neutrinos_only':nu.tolist(),
          'T_stress_free_same_background':no.tolist(),
          'max_delta_double_resolution':float(np.max(abs(base-smallstep))),
          'max_delta_shift_decoupling_by_100':float(shift),
          'radiation_u':u.tolist(),'radiation_amplitude_fnu_0.40523':waves.tolist(),
          'tail_grid_q_100_to_200_step':.25,
          'max_abs_T_on_tail_grid':max_abs,
          'max_power_suppression_on_tail_grid_alpha_1e8':1-1/(1+1e8*max_abs**2)},
          indent=2))
if __name__=='__main__': main()
