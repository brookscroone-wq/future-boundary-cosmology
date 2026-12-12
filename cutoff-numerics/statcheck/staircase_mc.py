"""Wishart Monte Carlo validation of the refined CAMB all-scale test."""
from pathlib import Path
import argparse, csv, os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import eigh

def mat(s):
    C=np.zeros((*s.shape[:-1],2,2))
    C[...,0,0]=s[...,0]
    C[...,1,1]=s[...,1]
    C[...,0,1]=C[...,1,0]=s[...,3]
    return C

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--core',type=Path,default=Path('../core'))
    p.add_argument('--out',type=Path,default=Path('.'))
    p.add_argument('--draws',type=int,default=4000000)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    z=np.load(args.core/'refined.npz')
    n=2*np.arange(2,31)+1
    s=z['gs'][:,:29]
    target=s[0]+z['f'][np.argmin(abs(z['alpha']-1e5)),:29]
    null=.5*(s+s[0])+z['gt'][:,:29]
    k=z['knee']
    pivot=null[np.argmin(abs(k-3.45))]
    ib=np.argmin(abs(k-2.9003758427504036))
    env=null[ib].copy()
    env[:,2]=null[ib+1,:,2]
    A=np.maximum(1/target[:,2]-1/pivot[:,2],0.)
    M=[]
    for X,Y in zip(mat(target),mat(pivot)):
        e,v=eigh(X,Y)
        M.append(v@np.diag(np.maximum(1-1/e,0.))@v.T)
    M=np.asarray(M)
    w=A*target[:,2]
    W=M@mat(target)
    ub=n@w
    sb=np.sqrt(2*n@(w*w))
    vt=n@np.trace(W,axis1=1,axis2=2)
    st=np.sqrt(2*n@np.trace(W@W,axis1=1,axis2=2))
    knots=np.arange(211)/40.-2
    seed=108315
    rng=np.random.default_rng(seed)
    rows=[]
    for name,c,calc in [('target',target,.5127098348),('upper_cell',env,.00128443457)]:
        L=np.linalg.cholesky(mat(c))
        F=L.transpose(0,2,1)@M@L
        count=0
        for start in range(0,args.draws,5000):
            dim=(min(5000,args.draws-start),len(n))
            # Bartlett factorization for two real Gaussian fields.
            b=rng.chisquare(n,dim)
            h=rng.chisquare(n,dim)
            j=rng.standard_normal(dim)
            p=rng.chisquare(n-1,dim)
            u=(b@(A*c[:,2])-ub)/sb
            v=(h@F[:,0,0]+(np.sqrt(h)*j)@(2*F[:,0,1])+
               (p+j*j)@F[:,1,1]-vt)/st
            cut=np.searchsorted(knots,u)
            count+=np.count_nonzero((cut<=210)&(v>np.maximum(-.70,-.09+.37*(cut/40.-2))))
        mc=count/args.draws
        sd=np.sqrt(calc*(1.-calc)/args.draws)
        rows.append(dict(law=name,seed=seed,draws=args.draws,analytic=calc,count=count,mc=mc,se=sd,z=(mc-calc)/sd))
        print(rows[-1],flush=True)
    with (args.out/'staircase_mc.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
