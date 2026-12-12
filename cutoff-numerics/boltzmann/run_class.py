"""CLASS transfer generation for the finite tensor boundary comparison."""
from pathlib import Path
import numpy as np
import os, subprocess, argparse, tempfile, json, time

here = Path(__file__).resolve().parent

def generate(folder, tag, scalar=False, scale=1, tau=.054, width=.5, method='recfast', massive=False):
    f=folder/tag
    thread=os.environ.copy()
    thread.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    settings={
        'output':'tCl,pCl', 'modes':'s' if scalar else 't',
        'h':.674,'omega_b':.0224,'omega_cdm':.315*.674**2-.0224,
        'T_cmb':2.7255,'N_ur':3.044,'YHe':.2454,'gauge':'synchronous',
        'A_s':2.1e-9,'reio_parametrization':'reio_camb','tau_reio':tau,
        'reionization_width':width,'recombination':method,'l_linstep':2,
        'l_logstep':1.003,'k_min_tau0':.005,
        'k_max_tau0_over_l_max':5.14,
        'write_warnings':'yes',
        'tol_thermo_integration':1.e-5,
        'reionization_optical_depth_tol':1.e-6,
    }
    if scalar: settings.update(n_s=.965,l_max_scalars=220, k_max_tau0_above_l_max=2600)
    if scalar and scale>1:
        settings.update(k_step_sub=.02/scale,k_step_super=.0015/scale,k_step_transition=.2,
                        perturbations_sampling_stepsize=.08/scale,tol_perturbations_integration=1.e-6,
                        q_linstep=.07/scale,q_logstep_spline=45./scale)
    if not scalar:
        settings.update(r=.01, n_t=0., alpha_t=0., tensor_method='exact', l_max_tensors=310,
                        l_max_g_ten=24, l_max_pol_g_ten=24,l_max_ur_ten=40,
                        k_step_sub=.028/scale,k_step_super=.0015/scale,k_step_transition=.2,
                        perturbations_sampling_stepsize=.06/scale,tol_perturbations_integration=1.e-6,
                        q_linstep=.036/scale,q_logstep_spline=45./scale)
    if massive: settings.update(N_ncdm=1,m_ncdm=.06,N_ur=2.0308,omega_cdm=.315*.674**2-.0224-.06/93.14)
    ini='\n'.join(f'{k} = {v}' for k,v in settings.items())+'\n'
    f.with_suffix('.ini').write_text(ini)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        (w/'cosmo.ini').write_text(ini)
        p=subprocess.run([here/'export_class','cosmo.ini'],env=thread,cwd=w,capture_output=True,text=True)
        print(tag,time.monotonic()-start,p.stdout,p.stderr,flush=True)
        f.with_suffix('.log').write_text(p.stdout+p.stderr)
        p.check_returncode()
        cl=np.loadtxt(w/'cl.dat')
        data=dict(ell=cl[:,0],ref=cl[:,1:])
        if not scalar:
            tab=np.fromfile(w/'kernel.bin',dtype=float).reshape(1+199*3,-1)
            data['q']=tab[0]*299792.458/67.4
            data['delta']=tab[1:].reshape(3,199,-1)
            print(tag,tab.shape,data['q'][[0,-1]],np.max(np.diff(data['q'])),flush=True)
        else:
            tab=np.fromfile(w/'kernel.bin',dtype=float).reshape(1+199*4,-1)
            data['q']=tab[0]*299792.458/67.4
            d=tab[1:].reshape(4,199,-1)
            data['delta']=np.stack([d[0]+d[1]+d[2],d[3]])
            print(tag,tab.shape,data['q'][[0,-1]],np.max(np.diff(data['q'])),flush=True)
        np.savez_compressed(f.with_suffix('.npz'),**data)

if __name__=='__main__':
    cases={'scalar':dict(scalar=True),'scalar2':dict(scalar=True,scale=1.2),'scalar3':dict(scalar=True,scale=1.8),'base':dict(),'fine':dict(scale=1.4),'coarse':dict(scale=.6),
           'hyrec':dict(scale=.6,method='hyrec'),'massive':dict(scale=.6,massive=True),
           'low_tau':dict(scale=.6,tau=.047),'high_tau':dict(scale=.6,tau=.061),'wide':dict(scale=.6,width=2.)}
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('runs',choices=list(cases),nargs='+')
    args=ap.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    for name in args.runs: generate(args.data,name,**cases[name])

