"""Build interpolation tables for the shared scalar + tensor cutoff test.
Both target and null use the very same transfer kernels, no data realization.
Run from core with --inputs pointing to pre-existing numerical grids.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss
import argparse,json,sys
from joint import knots

KEY=17011.2230021
def generate(path,tag,scalar,nstep,order):
    # Extra target and trial points are exact, not interpolated.
    alpha=np.unique(np.r_[0.,1.,1e4,KEY,1e5,1e6,1e7,1e8,np.geomspace(1e4,1e8,65)])
    knee=np.unique(np.r_[0.,np.geomspace(.1,30.,nstep),2.23,2.968465,5.8787872,13.55758])
    result=dict(alpha=alpha,knee=knee)
    diagnostics={}
    endpoint=np.loadtxt('stress_transfer.csv',delimiter=',',skiprows=1)
    transfer=CubicSpline(*endpoint.T,extrapolate=False)
    for typ,file in [('t','angular_all.npz'),('s',scalar)]:
        with np.load(path/file) as data:
            q,ell,d=data['q'],data['ell'].astype(float),data['delta']
            ref=data['scalar' if typ=='s' else 'tensor']
            cal=data['cal']
            diagnostics[typ+'_resolution']=[float(data['accuracy']),int(len(q))]
        assert np.array_equal(ell,np.arange(2,201))
        result['ell']=ell
        d[1 if typ=='s' else 0]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
        if typ=='s':
            edges=np.log(np.unique(np.r_[q,np.arange(q[0],70.,.05)]))
            z,w=leggauss(order)
            h=np.diff(edges)[:,None]/2
            logs=(edges[:-1,None]+(1+z)*h).ravel()
            wt=(w*h).ravel() * (np.exp(logs)*67.4/299792.458/.05)**(-.035)
        else:
            logs,wt,nlow=knots(q,transfer,100.,order,.06)
            t2=np.zeros_like(logs)
            t2[:nlow]=transfer(np.exp(logs[:nlow]))**2
        out=np.zeros((len(ell),4,len(logs)))
        for j in range(0,len(ell),8):
            sl=slice(j,j+8)
            delta=CubicSpline(np.log(q),d[:,sl],axis=-1)(logs)
            T,E=delta[:2]
            out[sl,0]=T*T
            out[sl,1]=E*E
            if typ=='t':out[sl,2]=delta[2]**2
            out[sl,3]=T*E
        out*=wt*cal
        integrals=out.sum(axis=-1)
        num=3 if typ=='t' else 2
        diagnostics[typ+'_max_auto_relerr']=abs(integrals[:,:num]/ref[:,:num]-1).max(axis=0).tolist()
        diagnostics[typ+'_max_TE_abs_norm']=float(np.max(abs(integrals[:,3]-ref[:,3])/np.sqrt(ref[:,0]*ref[:,1])))
        gain=ref[:,:num]/integrals[:,:num]
        out[:,:num]*=gain[:,:,None]
        out[:,3]*=np.sqrt(gain[:,0]*gain[:,1])[:,None]
        def project(x,fn):
            return np.concatenate([(fn(x[i:i+32,None])@out.reshape(-1,len(logs)).T).reshape(-1,len(ell),4)
                                   for i in range(0,len(x),32)])
        result['g'+typ]=project(knee,lambda b:1/np.sqrt(1+b**6*np.exp(-6*logs)))
        if typ=='t':result['f']=project(alpha,lambda a:1/(1+a*t2))
        del out
    np.savez_compressed(tag+'.npz',**result)
    Path(tag+'_checks.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(diagnostics,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=Path('../work'))
    p.add_argument('--tag',default='shared')
    p.add_argument('--scalar',default='scalar.npz')
    p.add_argument('--nstep',type=int,default=361)
    p.add_argument('--order',type=int,default=6)
    a=p.parse_args()
    generate(a.inputs,a.tag,a.scalar,a.nstep,a.order)
