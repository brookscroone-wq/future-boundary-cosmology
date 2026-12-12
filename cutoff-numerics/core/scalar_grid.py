"""Unlensed scalar T and E for the shared-scale experiment. CAMB 1.6.6."""
import argparse
import camb
import numpy as np

def make(out,acc):
    p=camb.CAMBparams()
    p.set_cosmology(H0=67.4,ombh2=.0224,omch2=.315*.674**2-.0224,
       mnu=0,nnu=3.044,tau=.054,TCMB=2.7255,YHe=.2454)
    p.InitPower.set_params(As=2.1e-9,ns=.965,r=0,nt=0)
    p.WantTensors=False
    p.WantScalars=True
    p.set_for_lmax(500,lens_potential_accuracy=0)
    p.set_accuracy(AccuracyBoost=acc,lAccuracyBoost=acc,lSampleBoost=50)
    p.Accuracy.SourcekAccuracyBoost=1
    p.Accuracy.IntkAccuracyBoost=2
    p.DoLensing=False
    r=camb.get_results(p)
    d=r.get_cmb_transfer_data('scalar')
    ell=d.L[d.L<=200]
    assert np.array_equal(ell,np.arange(2,201))
    flat=r.get_unlensed_scalar_cls(lmax=200,raw_cl=True,CMB_unit='muK')[ell,:]
    np.savez_compressed(out,q=d.q*299792.458/67.4,ell=ell,scalar=flat,delta=d.delta_p_l_k[:2,d.L<=200,:],
        cal=4*np.pi*2.1e-9*(p.TCMB*1e6)**2,accuracy=acc,camb_version=np.array(camb.__version__))
    print('Scalar',acc,len(d.q),d.q[[0,-1]],flat[0])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--accuracy',type=float,default=2)
    p.add_argument('--out',default='scalar.npz')
    a=p.parse_args()
    make(a.out,a.accuracy)
