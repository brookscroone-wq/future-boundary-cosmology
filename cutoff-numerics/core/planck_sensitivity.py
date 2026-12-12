"""Planck low-T + low-E conditional sensitivity to tau and r. Hold As fixed.
Use CAMB scalar lensing per shared template and recompute tensor quadrature.
"""
import camb
from pathlib import Path
import argparse
from planck_test import likelihoods,lensed_scalars
from joint import knots
from scipy.interpolate import CubicSpline
import numpy as np
import csv
def tensor(tau,boost):
    p=camb.CAMBparams()
    p.set_cosmology(H0=67.4,ombh2=.0224,omch2=.315*.674**2-.0224,
       mnu=0,nnu=3.044,tau=tau,TCMB=2.7255,YHe=.2454)
    p.InitPower.set_params(As=2.1e-9,ns=.965,r=.01,nt=0)
    p.WantScalars=False
    p.WantTensors=True
    p.DoLensing=False
    p.max_l_tensor=310
    p.max_eta_k_tensor=1600
    p.set_accuracy(AccuracyBoost=boost,lAccuracyBoost=boost,lSampleBoost=50)
    p.Accuracy.AccurateBB=True
    p.Accuracy.SourcekAccuracyBoost=boost
    p.Accuracy.IntkAccuracyBoost=2*boost
    res=camb.get_results(p)
    d=res.get_cmb_transfer_data('tensor')
    q=d.q*299792.458/67.4
    ell=d.L[d.L<=29]
    assert np.array_equal(ell,np.arange(2,30))
    flat=res.get_tensor_cls(lmax=29,raw_cl=False,CMB_unit='muK')[2:,:2]
    e=np.loadtxt('stress_transfer.csv',delimiter=',',skiprows=1)
    T=CubicSpline(*e.T,extrapolate=False)
    logs,w,n=knots(q,T,100.,6,.06)
    wv=np.exp(logs)
    y=CubicSpline(np.log(q),d.delta_p_l_k[:2,d.L<=29,:],axis=-1)(logs)**2*w
    y/=y.sum(axis=-1,keepdims=True)
    f=np.ones_like(wv)
    f[:n]=1/(1+17011.2230021*T(wv[:n])**2)
    return [flat,flat*(y@f).T,flat*(y@((1+(2.968465/wv)**6)**(-.5))).T]

def run(path,compute):
    tt,ee=likelihoods(path)
    def evaluate(d):
        u=np.pad(d,((2,0),(0,0)))
        return np.array([tt.log_likelihood(u[:,0]),ee.log_likelihood(u[:,1])])
    cases=[(.047,2),(.054,2),(.061,2),(.054,3)]
    if compute:
        ttgrid,ssgrid=[],[]
        for tau,boost in cases:
            print('transfer',tau,boost,flush=True)
            ttgrid.append(tensor(tau,boost))
            ssgrid.append(lensed_scalars([0.,2.968465],tau=tau,boost=boost))
        np.savez('sensitivity.npz',ttgrid=ttgrid,ssgrid=ssgrid)
    out=[]
    with np.load('sensitivity.npz') as d:
        for (tau,boost),t,s in zip(cases,d['ttgrid'],d['ssgrid']):
            for r in [.001,.01,.036]:
                base=evaluate(s[0]+r/.01*t[0])
                for label,i,j in [('boundary',0,1),('tensor_only',0,2),('both',1,2)]:
                    diff=evaluate(s[i]+r/.01*t[j])-base
                    out.append([tau,boost,r,label,*diff,diff.sum()])
    with open('sensitivity.csv','w') as f:
        w=csv.writer(f);w.writerow(['tau','boost','r','model','TT','EE','delta_logL']);w.writerows(out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--path',type=Path,default=Path('../work/planck'))
    p.add_argument('--compute',action='store_true')
    a=p.parse_args()
    run(a.path,a.compute)
