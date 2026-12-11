"""Project the soft terminal transfer through tensor CAMB and compare Gaussian skies."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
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

    def ratios(self, alpha):
        u=alpha*self.T2
        return 1 - self.weights @ (u/(1+u))


def kl(ratios,ell):
    x=ratios-1
    return .5*np.dot(2*ell+1,x-np.log1p(x))


def profile_amplitude(ratios,ell):
    w=2*ell+1
    gain=np.average(ratios,weights=w)
    return kl(ratios/gain,ell)


def evaluate(proj,alpha,lmax):
    use=proj.ell<=lmax
    ell=proj.ell[use]
    ratios=proj.ratios(alpha)[use]
    s=proj.bb[use]
    b=proj.lens[use]
    combined=(s*ratios+b)/(s+b)
    answer=[alpha,lmax,ratios[0],kl(ratios,ell),profile_amplitude(ratios,ell)]
    if np.any(b):
        def objective(a):
            return kl((s*ratios+b)/(a*s+b),ell)
        opt=minimize_scalar(objective,bounds=(0,1),method="bounded",options={'xatol':1e-10})
        answer+=[kl(combined,ell),min(objective(1),opt.fun)]
    else:
        answer += [np.nan,np.nan]
    return answer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angular',default='angular_transfer.npz')
    parser.add_argument('--endpoint',default='fluid_endpoint.csv')
    parser.add_argument('--out',default='sky')
    parser.add_argument('--cutoff',type=float,default=160)
    parser.add_argument('--order',type=int,default=4)
    parser.add_argument('--max-step',type=float,default=.12)
    args=parser.parse_args()
    proj=Projection(args.angular,args.endpoint,args.cutoff,args.order,args.max_step)
    print('Quadrature nodes',proj.nodes,'max CAMB reconstruction fractional error',proj.max_recon_error,flush=True)
    alphas=np.unique(np.r_[np.logspace(0,8,33),4.])
    summary=[]
    spectrum=[]
    for a in alphas:
        summary.extend(evaluate(proj,a,m) for m in (30,100,200,300))
        ratios=proj.ratios(a)
        spectrum.extend(zip(np.repeat(a,len(ratios)),proj.ell,ratios,proj.bb,proj.lens))
    def save(suffix,val,header):
        np.savetxt(args.out+suffix+'.csv',val,delimiter=',',header=header,comments='',fmt='%.12g')
    save('_scan',summary,'alpha,lmax,F2,D_fixed_tensor,D_amp_tensor,D_fixed_lensing,D_amp_lensing')
    save('_spectra',spectrum,'alpha,ell,ratio_tensor,tensor_C_ell_muK2,lensing_C_ell_muK2')
    crossings=[]
    for lmax in (200,300):
        for i,label in enumerate(['fixed_tensor','amp_tensor','fixed_lensing','amp_lensing'],3):
            for target in (.5,4.5):
                def fn(t):
                    return evaluate(proj,10.**t,lmax)[i]-target
                lo,hi=fn(0),fn(8)
                value=10.**brentq(fn,0,8) if lo<0<hi else np.nan
                crossings.append((label,lmax,target,value))
    with open(args.out+'_thresholds.csv','w') as out:
        out.write('model,lmax,nats,alpha\n')
        for label,lmax,target,v in crossings:
            out.write(f'{label},{lmax},{target},{v:.12g}\n')
    for alpha in [1,4,1e2,1e4,1e6,1e8]:
        print(evaluate(proj,alpha,200))
    print(crossings,flush=True)

if __name__=='__main__':
    main()
