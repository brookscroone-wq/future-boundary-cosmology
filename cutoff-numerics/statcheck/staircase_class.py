"""Independent CLASS projections of the fixed benchmark staircase.
Only NumPy and SciPy are required when --tables points to the reduced inputs.
"""
from staircase import argparse,Path,np,evaluate,simple,write,SIZE
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
import sys

def project_scalar(model,order,cuts):
    q=model['q']
    edges=np.unique(np.r_[q,.5,1.,3.,5.,100.])
    nodes,w=roots_legendre(order)
    l=edges[:-1,None]; h=.5*np.diff(edges)[:,None]
    k=(l+h*(1+nodes)).ravel()
    norm=4*np.pi*2.1e-9*(h*w).ravel()/k*(k*67.4/299792.458/.05)**(-.035)
    def resp(b):
        return 1-1/np.sqrt(1+(b[:,None]/k)**6)
    d=[];lo=[];wide=[]; cp=np.array([3.47,3.49,3.60])
    masks=[np.ones(len(k)),(k>.5)&(k<5.),(k>1.)&(k<3.)]
    bands=resp(cp)*np.array(masks)
    for j in range(0,199,20):
        t,e=CubicSpline(q,model['delta'][:,j:j+20],axis=-1)(k)
        K=np.stack([t*t,e*e,np.zeros_like(t),t*e],axis=1)*norm
        p=np.vstack([K.sum(-1)[None,:,:], (bands@K.reshape(-1,len(k)).T).reshape(3,len(t),4)])
        d.append(p)
        if j>=29:continue
        H=K[:29-j]
        L=H.reshape(-1,len(k)).T
        B=np.r_[masks[1]].reshape(-1,1)*L
        lo.append(np.vstack([resp(u)@L for u in np.array_split(cuts,24)]).reshape(len(cuts),len(H),4))
        wide.append(np.vstack([resp(u)@B for u in np.array_split(cuts,24)]).reshape(len(cuts),len(H),4))
    s=np.concatenate(d,axis=1)
    f=s[0]
    err=np.max(abs(f[:,:2]/model['ref'][:,:2]-1))
    c=np.max(abs(f[:,3]-model['ref'][:,3])/np.sqrt(f[:,0]*f[:,1]))
    return s,np.concatenate(lo,axis=1),np.concatenate(wide,axis=1),err,c

def prepare(source,data,sname,tname,order,step):
    sys.path.insert(0,str(source.resolve()))
    from crosscheck import amplitude_kernel,project
    cuts=np.unique(np.round(np.r_[np.arange(0.,6.,step),3.45,6.],10))
    s,lo,wide,err,c=project_scalar(np.load(data/(sname+'.npz')),order,cuts)
    endpoint=source/'inputs'/'sky'/'stress_transfer.csv'
    k,t2,m=amplitude_kernel(np.load(data/(tname+'.npz')),endpoint,order)
    target=s[0]+project(m,k,t2,[1.e5],'target')[0]
    upper_phi=project(m,k,t2,[3.47,3.49,3.60],'rival')+s[0]
    upper=upper_phi-np.array([.485,.49,.55])[:,None,None]*s[1:]
    part=[]
    for b in np.array_split(cuts,24):
        g=1/np.sqrt(1+(b[:,None]/k)**6)
        part.append((g@m[:29*4].T).reshape(len(b),29,4))
    T=s[0,:29]+np.vstack(part)
    return dict(target=target,upper=upper,knees=cuts,null_all=T-.50*lo,
                null_wide=T-.51*wide,auto_error=err,cross_error=c)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('../boltzmann'))
    p.add_argument('--data',type=Path)
    p.add_argument('--tables',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--out',type=Path,default=Path('.'))
    p.add_argument('--half-period',type=float,default=50.)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name,sname,o,step in [('base','scalar2',6,.02),('fine','scalar3',8,.01)]:
        fname='moments_class_'+name+'.npz'
        z=dict(np.load(a.tables/fname)) if a.tables else prepare(a.source,a.data,sname,name,o,step)
        if a.cache:
            a.cache.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(a.cache/fname,**z)
        n=np.arange(5,402,2)
        t=z['target']; k=z['knees']; j=np.argmin(abs(k-3.45))
        for i,(window,h,b,h2) in enumerate([('all',.485,3.47,.50),('wide',.49,3.49,.51),('narrow',.55,3.60,None)]):
            r,e=simple(t,z['upper'][i],n,a.half_period)
            assert r<.5
            row=dict(grid=name,window=window,max_auto_err=float(z['auto_error']),
                max_cross_err=float(z['cross_error']),h_upper=h,b_upper=b,pair_upper=r,h_lower=h2)
            if h2:
                result,cells=evaluate(t,z['null_'+window],k,n,j,(-.70,-.09,.37),a.half_period)
                row.update(result)
                write(a.out/('class_'+name+'_'+window+'_cells.csv'),cells)
                assert result['size_bound']<SIZE and result['power']>.5
            print(row,flush=True)
            rows.append(row)
    write(a.out/'staircase_class.csv',rows)
if __name__=='__main__':main()
