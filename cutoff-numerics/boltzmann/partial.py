"""Test fixed intersections for minimum common scalar fractions, using CAMB."""
from intersection import camb_data,intersect,here,SIZE
from crosscheck import write_rows
import numpy as np
import argparse
from pathlib import Path

# Theory-only design parameters. Every row is a different stated null.
# The nearest integration node to the stated pivot is used in each run.
settings=[(.05,2.06,.00175),(.10,2.27,.0025),(.25,2.66,.0066),
          (.50,2.66,.0215),(.75,2.66,.0323),(1.,2.34,.022)]

def condense(src,out):
    z=np.load(src)
    keep=z['knee']<=5
    i=np.argmin(abs(z['alpha']-1.e5))
    assert z['alpha'][i]==1.e5
    np.savez_compressed(out,knee=z['knee'][keep],alpha=np.array([1.e5]),
        gs=z['gs'][keep,:29,:],gt=z['gt'][keep,:29,:],f=z['f'][i:i+1,:29,:])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--core',type=Path,help='Optional path to CAMB shared.npz and refined.npz folder')
    ap.add_argument('--out',type=Path,default=here/'tables')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for tag in ['shared','refined']:
        path=here/'inputs'/(tag+'_low.npz')
        if args.core is not None:condense(args.core/(tag+'.npz'),path)
        for eta,pivot,rate in settings:
            target,null,cuts=camb_data(path,eta)
            j=np.argmin(abs(cuts-pivot))
            test=intersect(target,null,cuts,j,48)
            r,bins,*_=test(rate,rate,True)
            print(tag,eta,r['pivot'],r['size_upper'],r['power'],flush=True)
            other=intersect(target,null,cuts,j,96)(rate,rate)
            assert max(abs(other[k]-r[k]) for k in ['power','size_upper'])<1.e-8
            assert r['size_upper']<SIZE
            rows.append(dict(run=tag,minimum_scalar_fraction=eta,**r))
            write_rows(args.out/('bracket_'+tag+'_'+str(eta)+'.csv'),bins)
    write_rows(args.out/'partial_summary.csv',rows)

