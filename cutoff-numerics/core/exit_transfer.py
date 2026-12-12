"""Propagate the finite-slice state through a phenomenological exit to radiation.
The quantity compared with the asymptotic formula is the coefficient of the
regular radiation solution. No physical reheating sector or scalar fit is implied.
"""
import numpy as np
from scipy.integrate import solve_ivp
import csv

def radiation(q,qt,ne,width):
    k=q/qt
    x=np.exp(ne)
    # Amplitudes are divided by the future dust+vacuum amplitude (unphysical
    # common phase set to zero). Use d/d ln x as velocity.
    B=k*k+x*x+.25/x
    R=np.sqrt(k**6+27/64)
    h=np.sqrt(B)/x+0j
    H=np.sqrt(1+x**-3)
    v=h*((x*x-.125/x)/B-1-1j*R/(B*x*H))
    if width>0:
        def ode(n,y):
            hn,vn=y[1:].reshape(2,-1)
            t=n/width
            w=(3-2*t)*t*t
            X=x*np.exp(n)
            eps=(1-w)*1.5/(1+X**3)+2*w
            return np.r_[-eps*y[0],vn,-(3-eps)*vn-(k/(X*y[0]))**2*hn]
        sol=solve_ivp(ode,(0,width),np.r_[H,h,v],rtol=1.e-11,atol=1.e-14,
                      method='DOP853',max_step=width/12)
        assert sol.success
        H=sol.y[0,-1].real
        h,v=sol.y[1:,-1].reshape(2,-1)
    # Radiation h=C sin(z)/z+D cos(z)/z with z=k/(aH).
    z=k/(x*np.exp(width)*H)
    C=h*z*np.sin(z)+(h+v)*np.cos(z)
    D=h*z*np.cos(z)-(h+v)*np.sin(z)
    return np.max(z),np.max(abs(abs(C)**2-1)),np.max(abs(D/C))

def main():
    rows=[]
    for qc in [2.968465,13.55758,.59619]:
        qt=2*qc/np.sqrt(3)
        for ne in [8,12,18,24,40,55]:
            for width in [0.,1.,3.]:
                for top in [30.,510.]:
                    q=np.geomspace(.001,top,601)
                    rows.append([qc,qt,ne,width,top,*radiation(q,qt,ne,width)])
    with open('exit.csv','w') as f:
        wr=csv.writer(f)
        wr.writerow(['knee','q_t','N_start','transition_efolds','q_max','max_k_aH_end','max_abs_power_ratio_error','max_decaying_to_regular_coefficient'])
        wr.writerows(rows)
if __name__=='__main__':main()
