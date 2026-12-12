"""Generate ordinary floating-point covariance-ratio tables. Not interval-certified.

The legacy projection supplies the target covariances. A second, optional transform
uses different q grids, quadrature, subdivisions near roots and interpolation.
Both paths use new T/E whitening in the unit-diagonal sum/difference basis.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss
import sys

def alternate(data, endpoint, alpha, breaks):
    # Explicit q-space quadrature throughout instead of log-q for the main grid.
    q, ell = data['q'], data['ell'].astype(float)
    table = np.loadtxt(endpoint, delimiter=',', skiprows=1)
    T = CubicSpline(*table.T)
    roots=T.roots(extrapolate=False)
    roots=roots[(roots>q[0]) & (roots<100.)]
    widths=1e-4/abs(T(roots,1))
    offsets=widths[:,None]*np.geomspace(.15,25000.,24)[None,:]
    extra=np.r_[(roots[:,None]+offsets).ravel(),(roots[:,None]-offsets).ravel()]
    extra=extra[(extra>q[0]) & (extra<100.)]
    # Use every fourth native knee plus a dense uniform mesh to q=100.
    # Beyond the endpoint only the smooth factor has residual q dependence.
    edges=np.unique(np.r_[q[::4],q[-1],100.,np.arange(.04,100,.04),roots,extra])
    nodes,wt=leggauss(7)
    mid=(edges[:-1]+edges[1:])/2
    half=np.diff(edges)/2
    x=(mid[:,None]+half[:,None]*nodes).ravel()
    w=(half[:,None]*wt).ravel()/x
    t2=np.where(x<=100,T(x)**2,0)
    delta=data['delta']
    delta[0]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    # Interpolate in q away from the far IR.
    K=np.empty((len(ell),4,len(x)))
    for j in range(0,len(ell),6):
        s=slice(j,j+6)
        t,e,b=CubicSpline(q,delta[:,s,:],axis=-1)(x)
        for i,outer in enumerate([t*t,e*e,b*b,t*e]):
            K[s,i]=outer*w*data['cal']
    print('Nodes',len(x),'relative reconstruction error before calibration',
          abs(K[:,:3].sum(axis=-1)/data['tensor'][:,:3]-1).max(),flush=True)
    correction=data['tensor'][:,:3]/K[:,:3].sum(axis=-1)
    K[:,:3]*=correction[:,:,None]
    K[:,3]*=np.sqrt(correction[:,0]*correction[:,1])[:,None]
    def integrate(params,fn):
        accum=[]
        for j in range(0,len(params),96):
            Z=fn(params[j:j+96,None])
            accum.append((Z@K.reshape(-1,len(x)).T).reshape(len(Z),len(ell),4))
        return np.concatenate(accum)
    return integrate(alpha,lambda a:1/(1+a*t2)),integrate(breaks,lambda c:1/np.sqrt(1+c**6*x**-6))

def offsets(A,B):
    d=A-B
    x=d[:,:,0]/B[:,:,0]
    y=d[:,:,1]/B[:,:,1]
    k=np.sqrt(B[:,:,0]*B[:,:,1])
    c=d[:,:,3]/k
    p=B[:,:,3]/k
    plus=(x+y+2*c)/(2*(1+p))
    minus=(x+y-2*c)/(2*(1-p))
    center=(plus+minus)/2
    spread=np.hypot((plus-minus)/2,(x-y)/(2*np.sqrt(1-p*p)))
    return np.stack((d[:,:,2]/B[:,:,2],center-spread,center+spread),axis=2).reshape(len(A),-1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=Path('../inputs/future-boundary-tests'))
    ap.add_argument('--grid',type=Path,default=Path('../work/angular_all.npz'))
    ap.add_argument('--alternate',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('ratios.npz'))
    args=ap.parse_args()
    pr=args.base/'experiments/primary'
    sys.path.insert(0,str(pr.resolve()))
    sys.dont_write_bytecode=True
    from enclose import project_many
    knees=np.loadtxt(pr/'trial_knees.csv',skiprows=1,delimiter=',')
    oracle=np.loadtxt(pr/'tensor_knees.csv',skiprows=1,delimiter=',')
    assert np.all(knees[:,:2]==oracle[:,:2]) and np.all(knees[:-1,1]==knees[1:,0])
    grid=np.r_[knees[:,0],knees[-1,1]]
    assert grid[0]==1 and grid[-1]==1e8
    breaks=np.r_[knees[:,2],oracle[:,2]]
    data=np.load(args.grid)
    nu=np.repeat(2*data['ell']+1,3).astype(int)
    A,B=(alternate if args.alternate else project_many)(data,args.base/'sky/stress_transfer.csv',grid,breaks)
    print('Covariances computed', A.shape,B.shape,flush=True)
    out={'nu':nu,'grid':grid,'knees':knees[:,2],'oracle_knees':oracle[:,2]}
    for label,base,null in [('joint',data['scalar'],B[:len(knees)]),('isolated',0.,B[len(knees):])]:
        right=A*3.6+base
        left=null*3.6+base
        lo=offsets(right[1:],left)
        hi=offsets(right[:-1],left)
        print(label,'max nonmonotonic error',np.max(lo-hi),'minimum ratio',np.min(lo)+1)
        assert np.max(lo-hi)<1.e-11 and np.min(lo)>-1
        out[label+'_lo']=np.minimum(lo,hi)
        out[label+'_hi']=np.maximum(lo,hi)
    np.savez_compressed(args.out,**out)
if __name__=='__main__':main()

