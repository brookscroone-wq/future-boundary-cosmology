"""Smeared physical energy excess over a low-energy state on the same geometry.

Two canonical massless-field analogues. Cosmic-time smearing f^2 with f a
C-infinity bump in log a. The state-dependent difference cancels common
geometric subtractions. No claim for the full tensor stress of gravity.
"""
import numpy as np
from branches import background,state,write_csv
from scipy.integrate import cumulative_simpson,simpson

def excess(k,a,b,n):
    N=np.linspace(np.log(a),np.log(b),n+1)
    x=np.exp(N)
    h=background(x)[0]
    A,r=state(x,k[:,None])
    phase=cumulative_simpson(-r.imag/h,x=N,axis=1,initial=0.)
    z=np.linspace(-1,1,n+1)
    w=np.zeros_like(z)
    w[1:-1]=np.exp(-2./(1.-z[1:-1]**2))
    # Physical-time measure in N is x/h. H_phys/H_I=h/x.
    rho_weight=w/(x**3*h)
    norm=w@(h/x)
    d=r-h
    u=A*np.exp(-1j*phase)
    c1=(A**2*(abs(d)**2+k[:,None]**2))@rho_weight
    c2=(u**2*(d**2+k[:,None]**2))@rho_weight
    assert np.min(c1-abs(c2))>0
    # c1 - sqrt(c1**2-|c2|**2), in a stable representation
    gap=abs(c2)**2/(c1+np.sqrt((c1-abs(c2))*(c1+abs(c2))))
    return k**3 * gap /norm

def run():
    rows=[]
    for a,b in [(.05,.2),(.25,1.),(.5,2.),(1.,4.)]:
        for n in (1024,2048):
            k=np.geomspace(.0001,400.,n*2+1)
            arr=np.concatenate([excess(v,a,b,n) for v in np.array_split(k,len(k)//60+1)])
            for cutoff in [20,40,80,160,320,400]:
                mask=k<cutoff+.001
                integrated=simpson(arr[mask],x=np.log(k[mask]))
                ratio=.01*2.1e-9/12*integrated
                rows.append([a,b,n,k[mask][-1],integrated,ratio])
            print(rows[-1],flush=True)
    write_csv('energy_gap.csv','x_lo,x_hi,n_times,kappa_last,gap_integral,ratio_r001_As21e9',rows)
if __name__=='__main__':run()
