"""Inverse quadratic EFT example. No data or fitted power grids required."""
from pathlib import Path
import csv,json,argparse,numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma,hankel1
from scipy.optimize import brentq

AS,NS,R,KSTAR=2.1e-9,.965,.01,.05
NU=(4-NS)/2; P=NU-.5
F=2**(2*NU-3)*(gamma(NU)/gamma(1.5))**2
E=F*R/16
HI=np.pi*np.sqrt(R*AS/2)  # in reduced Planck units
QSTAR=KSTAR*299792.458/67.4
SI,XI=.45,.5
NI=np.log(SI); NF=58.
QGRID=np.unique(np.r_[np.geomspace(.001,510.,31),.5,1.,2.,3.,4.,5.,6.,10.,50.,QSTAR])
def ode(rhs,ab,initial,tol,**kw):
    sol=solve_ivp(rhs,ab,initial,method='DOP853',rtol=tol,atol=tol*.01,**kw)
    if not sol.success: raise RuntimeError(sol.message)
    return sol

def background(Q):
    def eps(n,h,w):
        return E*np.exp((2*P-2)*(n-np.log(Q)))*(h/w)**(2*P)
    def rhs(n,Y):
        h,w=Y
        e=eps(n,h,w)
        return [-e*h,(1-e)*w-1]
    def shoot(hf):
        # A finite endpoint condition on the arbitrary conformal-time origin.
        wf=brentq(lambda w:(1-eps(NF,hf,w))*w-1,1.,1.1)
        return ode(rhs,(NF,NI-22.),[hf,wf],1e-13,dense_output=True,max_step=.2)
    hf=brentq(lambda a:shoot(a).sol(NI)[0]-1,.6,1.,xtol=2.e-14)
    sol=shoot(hf)
    def bg(n):
        h,w=sol.sol(n)
        e=eps(n,h,w)
        return h,w,e
    return bg

def construct(Q):
    bg=background(Q)
    # X=ln x, N=ln(a/a_t). The sound time is u=K int c_T d eta.
    def dx(n,X):
        h=bg(n)[0]
        return np.exp(n-X)*np.sqrt(1+np.exp(-3*X))/h
    pump=ode(dx,(NI,NF),[np.log(XI)],2e-13,dense_output=True,max_step=.1)
    def env(n):
        X=pump.sol(n)[0]
        h,w,e=bg(n)
        u=dx(n,X)
        c=np.exp(2*(n-X))
        return h,w,e,X,u,c
    return bg,env

def speed(n,env,start,width):
    h,w,eps,X,u,c=env(n)
    t=np.clip((n-start)/width,0.,1.)
    # C-infinity step through the logarithm of c_T. Endpoint exponentials
    # and every finite derivative of their tails tend to zero.
    if t<=0.: return c,2*(1-u),eps,h
    if t>=1.: return 1.,0.,eps,h
    left=np.exp(-1/t);right=np.exp(-1/(1-t))
    g=left/(left+right)
    gp=g*(1-g)*(1/t**2+1/(1-t)**2)/width
    return np.exp((1-g)*np.log(c)),2*(1-g)*(1-u)-gp*np.log(c),eps,h

def tensor(k,env,start,width,tol):
    # Normalize gamma so its asymptotic complex amplitude has modulus 1.
    h,w,e,X,dx,c=env(NI)
    x=np.exp(X)
    U=.5/x+2*x*x
    B=k*k+U/2
    W=np.sqrt(k**6+27/64)/B
    # dU/dx=0 exactly for x_i=1/2. Initial derivative includes the pump.
    Z=np.sqrt(B)/x+0j
    Zn=(-dx-1j*W*c/(SI*h))*Z
    initial=np.array([Z,Zn])
    def rhs(n,state):
        c,ctprime,e,h=speed(n,env,start,width)
        a,v=state
        return np.array([v,-(3-e-2*ctprime)*v-(k*c*np.exp(-n)/h)**2*a])
    # Solve through the transition and another eight e-folds of inflation.
    for a,b in [(NI,start),(start,start+width),(start+width,start+width+8)]:
        initial=ode(rhs,(a,b),initial,tol,max_step=.12).y[:,-1]
    return abs(initial[0])**2,abs(initial[1])

def scalar(q,qt,bg,tol):
    # Independent integration of zeta(N), starting at -k eta = 80.
    k=q/qt
    def xeta(n):
        h,w,e=bg(n)
        return k*np.exp(-n)*w/h
    n0=brentq(lambda n:xeta(n)-80.,NI-22.,NF)
    x=xeta(n0)
    h,w,e=bg(n0)
    # zeta / zeta_f, with the irrelevant constant overall phase removed.
    C=1j*np.pi/(2**NU*gamma(NU))
    z=C*x**NU*hankel1(NU,x)
    v=-C*x**(NU+1)*hankel1(NU-1,x)/w
    def rhs(n,Y):
        h,w,e=bg(n)
        z,v=Y
        flow=2*(P/w-1)
        return [v,-(3-e+flow)*v-(k*np.exp(-n)/h)**2*z]
    sol=ode(rhs,(n0,24.),[z,v],tol,max_step=.18)
    return abs(sol.y[0,-1])**2,abs(sol.y[1,-1])

def perform(b,tol,folder,tag):
    qt=2*b/np.sqrt(3); Q=QSTAR/qt
    bg,env=construct(Q)
    Nstar=brentq(lambda n:np.exp(n)*bg(n)[0]-Q,NI,NF)
    grid=np.linspace(NI,NF,30001)
    h,w,e,X,u,c=env(grid)
    eta2=2*(P/w-1)
    res=dict(b=b,qt=qt,Q=Q,H_I=HI,E=E,F=F,N_i=NI,N_f=NF,
        H_i_over_H_I=float(h[0]),H_f_over_H_I=float(h[-1]),eps_min=float(e.min()),eps_max=float(e.max()),
        flow_min=float(eta2.min()),flow_max=float(eta2.max()),
        cmin=float(c.min()),cmax=float(c.max()),max_abs_speed_flow=float(2*np.max(abs(1-u))),
        Npivot=Nstar, Hpivot_over_H_I=float(bg(Nstar)[0]),eps_pivot=float(bg(Nstar)[2]),
        n_s=4-2*NU,A_s=F*HI**2/(8*np.pi**2*E),r=(2*HI**2/np.pi**2)/(F*HI**2/(8*np.pi**2*E)),
        tol=tol)
    assert min(c)>0 and max(c)<=1 and min(e)>0 and max(e)<1
    rows=[]
    for lnxf in [8.,12.,16.]:
        start=brentq(lambda n:env(n)[3]-lnxf,NI,NF)
        for width in [1.,3.]:
            top=0
            for q in QGRID:
                amp,d=tensor(q/qt,env,start,width,tol)
                top=max(abs(amp-1),top)
                rows.append(dict(sector='tensor',q=q,k_Mpc=q*67.4/299792.458,ln_x_start=lnxf,
                      N_start=start,width=width,c_start=float(env(start)[5]),error=amp-1,d_abs=d))
            print(lnxf,width,start,env(start)[5],top,flush=True)
            res['max_tensor_error_%d_%d'%(lnxf,width)]=top
    top=0.
    for q in QGRID:
        amp,d=scalar(q,qt,bg,tol)
        top=max(abs(amp-1),top)
        rows.append(dict(sector='scalar',q=q,k_Mpc=q*67.4/299792.458,ln_x_start='',N_start='',width='',c_start='',error=amp-1,d_abs=d))
    res['max_scalar_error']=top
    res['n_modes']=len(QGRID)
    print(json.dumps(res,indent=2))
    folder.mkdir(parents=True,exist_ok=True)
    with open(folder/(tag+'.csv'),'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    (folder/(tag+'.json')).write_text(json.dumps(res,indent=2)+'\n')
    np.savetxt(folder/(tag+'_background.csv'),np.c_[grid,h,w,e,eta2,X,c,2*(1-u)][::30],delimiter=',',
            header='N,H_over_HI,w,eps,eps2,ln_x,cT_before_return,dln_cT_dN',comments='')
    assert top<1e-7 and res['max_tensor_error_12_1']<1e-6 and res['max_tensor_error_12_3']<1e-6

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--b',type=float,default=3.9865886514554)
    ap.add_argument('--tol',type=float,default=3.e-10)
    ap.add_argument('--tag',default='reference')
    ap.add_argument('--folder',type=Path,default=Path('.'))
    args=ap.parse_args()
    perform(args.b,args.tol,args.folder,args.tag)
