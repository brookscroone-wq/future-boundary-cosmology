"""Adapted from Croone, Zenodo 10.5281/zenodo.25079122, MIT. Retain nodes and weights for both spectra."""
import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss


class Projection:
    def __init__(self, angular, endpoint, cutoff=160., order=4, max_step=.12):
        with np.load(angular) as inp:
            q, delta, self.ell = inp['q'], inp['delta'], inp['ell']
            self.bb = inp['bb']
            self.lens = inp['lensing'] if 'lensing' in inp else np.zeros_like(self.bb)
            cal = inp['baseline_calibration']
        e=np.loadtxt(endpoint,delimiter=',',skiprows=1)
        eq,et=e[:,0],e[:,1]
        # The grid describes signed amplitudes: interpolate T before squaring it.
        es=CubicSpline(eq,et,extrapolate=False)
        xmin=q[0]
        xmax=min(eq[-1],cutoff,q[-1])
        if eq[0] > xmin or xmax <= xmin: raise ValueError("Insufficient terminal coverage")
        roots=es.roots(extrapolate=False)
        roots=roots[(roots>xmin)&(roots<xmax)]
        width=1e-4/abs(es(roots,1))   # width at alpha=1e8
        # Add integration breakpoints around every narrow transmission peak.
        layers=[roots]
        for fac in 2.**np.arange(-1,16):
            take=fac*width < .5
            layers.extend([roots[take]+fac*width[take],roots[take]-fac*width[take]])
        edges=np.unique(np.r_[xmin,xmax,q[(q>xmin)&(q<xmax)],
                              np.arange(xmin,xmax,max_step),*layers])
        edges=edges[(edges>=xmin)&(edges<=xmax)]
        # Intervals and Gauss weights in ln(k), the measure in the angular integral.
        edges=np.log(edges)
        centers=(edges[1:]+edges[:-1])/2
        half=np.diff(edges)/2
        nodes,weights=leggauss(order)
        z=(centers[:,None]+half[:,None]*nodes).ravel()
        weights=(half[:,None]*weights).ravel()
        self.logq = z
        self.T2=es(np.exp(z))**2
        self.weights=np.empty((len(self.ell),len(z)))
        self.normal=np.empty(len(self.ell))
        lq=np.log(q)
        high=q>xmax
        high_q=np.r_[xmax,q[high]]
        for j in range(0,len(self.ell),6):
            sl=slice(j,j+6)
            ds=CubicSpline(lq,delta[sl],axis=1)
            mat=ds(z)**2*weights
            self.weights[sl]=mat
            high_val=np.column_stack([ds(np.log(xmax)),delta[sl][:,high]])
            high_norm=np.trapezoid(high_val**2,np.log(high_q),axis=1)
            self.normal[sl]=mat.sum(axis=1)+high_norm
        self.weights/=self.normal[:,None]
        self.max_recon_error=float(np.max(np.abs(self.normal*cal/self.bb-1)))
        self.nodes=len(z)
        # Project a smooth comparison spectrum on the full retained CAMB grid.
        self.BB_quadrature=np.empty((len(self.ell),len(high_q)))
        high_log = np.log(high_q)
        trapezoid = np.diff(high_log)
        high_weights = (np.r_[0,trapezoid]+np.r_[trapezoid,0])/2
        for j in range(0,len(self.ell),6):
            sl=slice(j,j+6)
            ds=CubicSpline(lq,delta[sl],axis=1)
            high_val=np.column_stack([ds(np.log(xmax)),delta[sl][:,high]])
            self.BB_quadrature[sl]=high_val**2*high_weights/self.normal[sl,None]
        self.full_logq = np.r_[z,high_log]
        self.full_weight = np.hstack((self.weights,self.BB_quadrature))
        assert np.max(abs(self.full_weight.sum(axis=1)-1)) < 1e-12

    def ratios(self, alpha):
        u=alpha*self.T2
        return 1 - self.weights @ (u/(1+u))


def kl(ratios,ell):
    x=ratios-1
    return .5*np.dot(2*ell+1,x-np.log1p(x))


