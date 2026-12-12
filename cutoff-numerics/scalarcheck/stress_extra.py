"""Cross-check for the energy density in the convention
of Eq. (2.22) of Boyanovsky, de Vega and Sanchez, astro-ph/0607508.
"""
import numpy as np
from tensor_state import squeeze,AS
from scipy.integrate import quad
def value(b,window,D):
    def f(x):
        q=np.exp(x)
        s,ds=squeeze(np.array([q]),b,window)
        n,m=np.sinh(s[0])**2,.5*np.sinh(2*s[0])
        y=D*q
        return 4*AS*y*y*((7+2*y*y)*n+m*np.sqrt(49+36*y*y))
    return quad(f,np.log(window[0]),np.log(window[3]),points=np.log(window[1:3]),epsabs=1.e-13,epsrel=1.e-11)[0]
if __name__=='__main__':
    print("b,D,rho_upper")
    for b in (2.968465,3.9865886514554):
        for d in (4,5,6,10,20):
            print(b,d,value(b,(.4,.5,24.,30.),d),sep=",")
