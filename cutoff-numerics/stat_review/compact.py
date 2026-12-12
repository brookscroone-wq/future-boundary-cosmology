"""Round two computed Gaussian response tables outward to integer ticks."""
from pathlib import Path
import argparse
import numpy as np
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--first',type=Path,default=Path('ratios.npz'))
    p.add_argument('--second',type=Path,default=Path('alt.npz'))
    p.add_argument('--out',type=Path,default=Path('brackets.npz'))
    p.add_argument('--denominator',type=int,default=10**7)
    p.add_argument('--pad',type=int,default=10)
    args=p.parse_args()
    a,b=np.load(args.first),np.load(args.second)
    out={'denominator':args.denominator,'pad':args.pad}
    for k in ('nu','grid','knees','oracle_knees'):
        assert np.array_equal(a[k],b[k])
        out[k]=a[k]
    for k in ('joint_lo','joint_hi','isolated_lo','isolated_hi'):
        x,y=a[k],b[k]
        lower=k.endswith('_lo')
        z=np.minimum(x,y) if lower else np.maximum(x,y)
        bound=np.floor(z*args.denominator)-args.pad if lower else np.ceil(z*args.denominator)+args.pad
        assert np.max(np.abs(bound))<2**31
        # Check containment beyond all plausible multiply/divide rounding errors.
        diff=z-bound/args.denominator if lower else bound/args.denominator-z
        assert np.min(diff)>(args.pad-1e-4)/args.denominator
        out[k]=bound.astype(np.int32)
        print(k,'max cross-projection difference',np.max(np.abs(x-y)),'padding floor',np.min(diff))
    np.savez_compressed(args.out,**out)
if __name__=='__main__':main()

