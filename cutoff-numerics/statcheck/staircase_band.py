"""Band-limited version. Requires Stage 1 scalar transfer files in ../work
(relative to core). Regenerate as specified in the guide or supply cached
reduced moment tables via --tables DIR. Use --cache DIR to store those tables.
"""
from staircase import argparse,Path,np,os,evaluate,simple,write,SIZE
import sys
def prepare(core,tag):
    orig=Path.cwd()
    sys.path.insert(0,str(core))
    try:
        os.chdir(core)
        from bands import kernels
        name,order=('scalar',6) if tag=='shared' else ('scalar3',8)
        null=[]; target=[]; narrow=[]; bwide=[]
        for i in range(0,199,25):
            s,t,k,gt,diff=kernels(tag,name,order,slice(i,i+25))
            dw=diff(.5,5.)
            dn=diff(1.,3.)
            j=np.argmin(abs(k-3.49))
            m=np.argmin(abs(k-3.60))
            bwide.append(s+gt[j]-.49*dw[j])
            narrow.append(s+gt[m]-.55*dn[m])
            if i<29:null.append(s[:29-i]+gt[:,:29-i]-.51*dw[:,:29-i])
            target.append(t)
        return dict(target=np.concatenate(target),knees=k,
                    low_null=np.concatenate(null,axis=1),
                    wide_upper=np.concatenate(bwide),narrow_upper=np.concatenate(narrow),
                    wide_b=k[j],narrow_b=k[m])
    finally:
        os.chdir(orig)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--core',type=Path,default=Path('../core'))
    p.add_argument('--tables',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--out',type=Path,default=Path('.'))
    p.add_argument('--half-period',type=float,default=50.)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results=[]; bounds=[]
    for tag in ['shared','refined']:
        filename='moments_'+tag+'.npz'
        data=dict(np.load(args.tables/filename)) if args.tables else prepare(args.core.resolve(),tag)
        if args.cache:
            args.cache.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(args.cache/filename,**data)
        n=np.arange(5,402,2)
        t=data['target']; k=data['knees']
        for window,h in [('wide',.49),('narrow',.55)]:
            r,e=simple(t,data[window+'_upper'],n,args.half_period)
            bounds.append(dict(grid=tag,window=window,h=h,b=data[window+'_b'],pair_upper=r,truncation_bound=e))
            print(tag,window,h,'upper',r,flush=True)
            assert r<.5
        j=np.argmin(abs(k-3.45))
        params=(-.70,-.09,.37)
        result,rows=evaluate(t,data['low_null'],k,n,j,params,args.half_period)
        print(tag,'wide',.51,'lower',result['power'],'size',result['size_bound'],flush=True)
        results.append(dict(grid=tag,window='wide',h=.51,floor=params[0],a=params[1],slope=params[2],**result))
        write(args.out/(tag+'_wide_staircase_cells.csv'),rows)
        assert result['power']>.50 and result['size_bound']<SIZE
    write(args.out/'staircase_band.csv',results)
    write(args.out/'pair_band.csv',bounds)
if __name__=='__main__':main()
