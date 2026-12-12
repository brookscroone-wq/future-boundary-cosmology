"""Cross-check the dust+Lambda terminal solution and its formal phase average."""
import csv
import numpy as np
from scipy.integrate import solve_ivp,quad
from scipy.interpolate import CubicSpline

M=.315
L=1-M


def analytic(q):
    c=np.sqrt(27*M*M*L+64*q**6)
    def phase_density(x):
        a=np.exp(x)
        E=np.sqrt(M/a**3+L)
        y=M/a**3+4*q*q/a**2+4*L
        return c/(2*a**3 * E * y)
    phase=quad(phase_density,-42.,25.,epsabs=1.e-12,epsrel=5.e-13,limit=500)[0]
    amplitude=6*M*np.sqrt(L)/c
    return amplitude*np.sin(phase),amplitude,phase


def ode(q):
    # h_NN + (3+dlnE/dN) h_N + (q/aE)^2 h = 0.
    # In the early matter regime h=1-(k eta)^2/10 + ...
    def rhs(x,y):
        a=np.exp(x)
        E2=M/a**3+L
        return y[1],-(3-1.5*M/a**3/E2)*y[1] - (q/a)**2/E2*y[0]
    term=.4*q*q*np.exp(-30.)/M
    sol=solve_ivp(rhs,(-30,17),[1-term,-term],method='DOP853',rtol=2.e-12,atol=3.e-15)
    assert sol.success
    return sol.y[0,-1]+.5*sol.y[1,-1]


if __name__=='__main__':
    stress=CubicSpline(*np.loadtxt('stress_transfer.csv',delimiter=',',skiprows=1).T)
    qs=np.unique(np.r_[0.,.01,.1,.25,.5,1.,1.5,2.,3.,4.,5.,10.,20.,np.geomspace(.025,35.,40)])
    rows=[]
    for q in qs:
        t,h,phase=analytic(q)
        exact=ode(q)
        rows.append([q,t,exact,abs(t-exact),h,phase,stress(q)])
    np.savetxt('analytic_check.csv',rows,delimiter=',',comments='',header='q,T_analytic,T_ode,abs_error,amplitude,phase,T_full_stress')
    print('Max. absolute transfer discrepancy',max(row[3] for row in rows))
    assert max(row[3] for row in rows)<2.e-10
