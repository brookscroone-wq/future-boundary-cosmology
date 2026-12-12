"""Intersection of B-deficit and TE-excess likelihood-ratio tests for a common cutoff."""
from pathlib import Path
import argparse,sys
import numpy as np
from scipy.interpolate import CubicSpline
from crosscheck import amplitude_kernel,quadrature,project,ratios,write_rows,kl

here=Path(__file__).resolve().parent

def scalar_kernel(model,endpoint,order):
    q=model['q']
    k,w,_=quadrature(q,CubicSpline(*np.loadtxt(endpoint,delimiter=',',skiprows=1).T),order)
    theta,e=CubicSpline(q,model['delta'][:,:29],axis=-1)(k)
    norm=w*4*np.pi*2.1e-9*(k*67.4/299792.458/.05)**(-.035)
    m=np.stack([theta**2,e**2,np.zeros_like(e),theta*e],axis=1)*norm
    flat=m.sum(axis=-1)
    native=model['ref'][:29]
    diag=np.max(abs(flat[:,:2]/native[:,:2]-1),axis=0)
    cross=np.max(abs(flat[:,3]-native[:,3])/np.sqrt(native[:,0]*native[:,1]))
    return k,m,flat,diag,cross

def compute(args,s_tag,t_tag,order):
    from power_bound import pair_power
    q_c=args.qc
    alpha=args.alpha
    endpoint=args.old/'sky'/'stress_transfer.csv'
    scalar=np.load(args.data/(s_tag+'.npz'))
    tensor=np.load(args.data/(t_tag+'.npz'))
    k,sk,s0,errs,cross=scalar_kernel(scalar,endpoint,order)
    sg=sk@(1/np.sqrt(1+(q_c/k)**6))
    k,tsq,tk=amplitude_kernel(tensor,endpoint,order)
    tg=project(tk,k,tsq,[q_c],'rival')[0][:29]
    tf=project(tk,k,tsq,[alpha],'target')[0][:29]
    eig=ratios(tf+s0,tg+sg)
    nu=2*np.arange(2.,31.)+1
    rows=[]
    for j in range(29):
        rows.append(dict(ell=j+2,F_over_G=eig[j,0],te_lo=eig[j,1],te_hi=eig[j,2],
                         scalar_tt=sg[j,0]/s0[j,0],scalar_ee=sg[j,1]/s0[j,1]))
    write_rows(args.out/(s_tag+'_shared_ratios.csv'),rows)
    bb=eig[:,0];te=eig[:,1:].ravel()
    r=bb<1; t=te>1
    p_b=pair_power(bb[r],nu[r],order=96)
    p_te=pair_power(te[t],np.repeat(nu,2)[t],order=96)
    return dict(scalar=s_tag,tensor=t_tag,n_scalar=len(scalar['q']),n_tensor=len(tensor['q']),order=order,
                alpha=alpha,qc=q_c,bb_count=r.sum(),te_count=t.sum(),
                bb_power=p_b,te_power=p_te,product=p_b*p_te,
                selected_D_B=kl(bb[r],nu[r]),selected_D_TE=kl(te[t],np.repeat(nu,2)[t]),
                max_dTT=errs[0],max_dEE=errs[1],max_abs_dTE_normalized=cross)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--old',type=Path,default=here/'inputs')
    ap.add_argument('--qc',type=float,default=2.23)
    ap.add_argument('--alpha',type=float,default=1e5)
    ap.add_argument('--out',type=Path,default=here/'tables')
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.old/'experiments'/'primary'))
    rows=[]
    for s,t,order in [('scalar','coarse',6),('scalar2','base',6),('scalar3','fine',8)]:
        if (args.data/(s+'.npz')).exists():
            row=compute(args,s,t,order);rows.append(row)
            print(s,row['bb_power'],row['te_power'],row['product'],flush=True)
    write_rows(args.out/'shared_summary.csv',rows)

