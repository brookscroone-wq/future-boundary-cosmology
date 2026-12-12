"""Conditional Planck 2018 low-l TT and EE data check, NOT a cosmological fit.
Uses the published native likelihood data with cobaya==3.6.2.
No observations calibrate the forecast tests in separate.py.
"""
from pathlib import Path
import csv,hashlib,io,urllib.request,zipfile,argparse
import numpy as np
from cobaya.likelihoods.planck_2018_lowl.TT import TT
from cobaya.likelihoods.planck_2018_lowl.EE import EE
from cobaya.install import _version_filename
from scipy.interpolate import CubicSpline

HASH={'T':'ca6310b737c314131e45144be85cfa0e526401e6f49592c79fcc799a43659e6d',
      'E':'7537a97805952b862198b4319bf2dbc286200b945631f96583f254fd42a4183c'}
def likelihoods(path):
    path.mkdir(parents=True,exist_ok=True)
    out=[]
    for field,cls in [('T',TT),('E',EE)]:
        name='planck_2018_low'+field+'.zip'
        f=path/name
        if not f.exists():
            url='https://github.com/CobayaSampler/planck_native_data/releases/download/v1/'+name
            f.write_bytes(urllib.request.urlopen(url,timeout=60).read())
        data=f.read_bytes()
        if hashlib.sha256(data).hexdigest()!=HASH[field]:raise ValueError('Data hash mismatch')
        dest=Path(cls.get_path(str(path.resolve())))
        dest.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for item in z.namelist():
                if not item.endswith('.txt') or Path(item).name!=item:raise ValueError(item)
                (dest/item).write_bytes(z.read(item))
        (dest/_version_filename).write_text('v1')
        out.append(cls(packages_path=str(path.resolve())))
    return out

def lensed_scalars(qcs,tau=.054,eta=1,boost=2):
    import camb
    p=camb.CAMBparams()
    p.set_cosmology(H0=67.4,ombh2=.0224,omch2=.315*.674**2-.0224,
       mnu=0,nnu=3.044,tau=tau,TCMB=2.7255,YHe=.2454)
    p.InitPower.set_params(As=2.1e-9,ns=.965,r=0,nt=0)
    p.WantTensors=False
    p.WantScalars=True
    p.set_for_lmax(2000,lens_potential_accuracy=0)
    p.set_accuracy(AccuracyBoost=boost,lAccuracyBoost=boost,lSampleBoost=1)
    r=camb.get_transfer_functions(p)
    k=np.geomspace(1.e-8,30.,7000)
    q=k*299792.458/67.4
    scalar=[]
    for qc in qcs:
        val=2.1e-9*(k/.05)**(-.035)*(1-eta+eta/np.sqrt(1+(qc/q)**6))
        power=camb.initialpower.SplinedInitialPower(ks=k,PK=val)
        r.power_spectra_from_transfer(power,silent=True)
        scalar.append(r.get_lensed_scalar_cls(lmax=29,raw_cl=False,CMB_unit='muK')[2:,:2])
    return np.asarray(scalar)

def run(filename,path,exact):
    tt,ee=likelihoods(path)
    def evaluate(d):
        u=np.pad(d,((2,0),(0,0)))
        return np.array([tt.log_likelihood(u[:,0]),ee.log_likelihood(u[:,1])])
    with np.load(filename+'.npz') as data:
        k,aa,ell,gs,gt,ft=[data[x] for x in ['knee','alpha','ell','gs','gt','f']]
    dl=(ell[:28]*(ell[:28]+1)/(2*np.pi))[:,None]
    scalar=gs[:,:28,:2]*dl
    alt=ft[:,:28,:2]*dl  # r=0.01
    tensor=gt[:,:28,:2]*dl
    if exact:
        kt=np.array([0.,1.,1.5,2.,2.23,2.5,2.968465,3.2,3.5,4.,4.5,5.,5.8787872,13.55758])
        linked=lensed_scalars(kt)
        np.savez('lensed_scalar.npz',knee=kt,dl=linked)
    with np.load('lensed_scalar.npz') as d: kt,linked=d['knee'],d['dl']
    # Exact lensed scalar re-evaluation at named points, plus a scan with
    # the flat-scalar lensing correction held fixed. Tensor C_l are primary.
    ref=evaluate(linked[0]+tensor[0])
    print('Flat reference, arbitrary offsets:',ref)
    rows=[]
    def save(label,a,c,e,s,t):
        sky=s+t
        ll=evaluate(sky)-ref
        rows.append([label,a,c,e,*ll,ll.sum(),sky[0,0],sky[0,1]])
    for a,t in zip(aa,alt):
        save('terminal',a,0,0,linked[0],t)
    for c,s,t in zip(k,scalar,tensor):
        for e in [0.,.25,.5,.75,1.]:
            save('scan_fixed_lensing',0,c,e,linked[0]+e*(s-scalar[0]),t)
    interp=CubicSpline(k,tensor,axis=0)
    for c,s,t in zip(kt,linked,interp(kt)):
        save('shared_lensed',0,c,1,s,t)
        print(rows[-1][:7],flush=True)
    with open(filename+'_planck.csv','w') as f:
        cw=csv.writer(f)
        cw.writerow(['model','alpha','qc','eta','dlogL_TT','dlogL_EE','dlogL_sum','D2_TT','D2_EE'])
        cw.writerows(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='shared')
    parser.add_argument('--path',type=Path,default=Path('../work/planck'))
    parser.add_argument('--compute',action='store_true')
    args=parser.parse_args()
    run(args.tag,args.path,args.compute)
