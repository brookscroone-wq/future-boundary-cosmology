"""Compare the future-boundary tensor template against a single primordial turnover."""
import argparse
from pathlib import Path
import json
import csv
import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss
from power_bound import pair_power

HERE = Path(__file__).resolve().parent
PAIR = [(17011.2230021, 2.968465), (1e8, 13.55758)]


def knots(q, spectrum, cutoff, order, step):
    roots = spectrum.roots(extrapolate=False)
    roots = roots[(roots>q[0]) & (roots<cutoff)]
    widths = 1e-4/np.abs(spectrum(roots,1))
    layers = [roots]
    for factor in 2.**np.arange(-1,16):
        delta = factor*widths
        ok = delta < .5
        layers.extend([roots[ok] + delta[ok],roots[ok] - delta[ok]])
    edges = np.unique(np.r_[q[0], cutoff, q[q<cutoff], np.arange(q[0],cutoff,step), *layers])
    edges = np.log(edges[(edges>=q[0]) & (edges<=cutoff)])
    low_center = (edges[1:]+edges[:-1])/2
    low_half = np.diff(edges)/2
    nodes,weights = leggauss(order)
    log_low = (low_center[:,None] + low_half[:,None]*nodes).ravel()
    wt_low = (low_half[:,None]*weights).ravel()
    log_high = np.log(np.r_[cutoff,q[q>cutoff]])
    wt_high = np.gradient(log_high)
    wt_high[[0,-1]] /= 2
    return np.r_[log_low,log_high], np.r_[wt_low,wt_high], len(log_low)


def project(data, endpoint, order, step, cutoff):
    q, ell, delta = data['q'], data['ell'].astype(float), data['delta']
    flat = data['tensor']
    tbl = np.loadtxt(endpoint,delimiter=',',skiprows=1)
    assert tbl[0,0] <= q[0] and tbl[-1,0]>=cutoff
    transfer = CubicSpline(tbl[:,0],tbl[:,1],extrapolate=False)
    lnq, weights, nlow = knots(q,transfer,cutoff,order,step)
    T2 = np.zeros_like(lnq)
    T2[:nlow] = transfer(np.exp(lnq[:nlow]))**2
    curves = [np.ones_like(lnq)]
    for alpha, knee in PAIR:
        curves.extend([1/(1+alpha*T2), 1/np.sqrt(1+(knee*np.exp(-lnq))**6)])
    kernel = np.asarray(curves)*weights*data['cal']
    # CAMB's tensor temperature line-of-sight function omits this spin factor.
    delta[0] *= np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    integrated = np.empty((len(curves),len(ell),4))
    for i in range(0,len(ell),6):
        sl = slice(i,i+6)
        T,E,B = CubicSpline(np.log(q),delta[:,sl,:],axis=-1)(lnq)
        for j,spec in enumerate([T*T,E*E,B*B,T*E]):
            integrated[:,sl,j] = kernel @ spec.T
    diag = np.max(np.abs(integrated[0,:,:3] / flat[:,:3] - 1),axis=0)
    cross = np.max(abs(integrated[0,:,3]-flat[:,3])/np.sqrt(flat[:,0]*flat[:,1]))
    # Match each unweighted diagonal exactly. Rescale TE by the geometric
    # mean of the TT and EE factors to preserve positive definiteness.
    corr = flat[:,:3] / integrated[0,:,:3]
    integrated[:,:,:3] *= corr
    integrated[:,:,3] *= np.sqrt(corr[:,0]*corr[:,1])
    checks = dict(ell_max=ell[-1],q_nodes=len(q),nodes=len(lnq),order=order,
                  max_step=step,cutoff=cutoff,max_relative_TT_EE_BB=diag.tolist(),
                  max_abs_TE_in_units_of_sqrt_TT_EE=float(cross),
                  accuracy=float(data["accuracy"]),camb=str(data["camb_version"]))
    return integrated, checks


def pair_ratios(alt, null):
    # For each multipole, whiten the alternative with the null covariance.
    def covariance(c):
        mat = c[:,[0,3,3,1]].reshape((-1,2,2))
        return mat
    a, b = covariance(alt), covariance(null)
    L = np.linalg.cholesky(b)
    W = np.linalg.inv(L)
    te = np.linalg.eigvalsh(W @ a @ W.swapaxes(-1,-2))
    assert (te>0).all()
    return np.column_stack([alt[:,2]/null[:,2], te])


def divergence(ratio, nu):
    x = ratio-1
    return .5*np.dot(nu,x-np.log1p(x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sky',type=Path,required=True)
    p.add_argument('--angular',type=Path,default=Path('angular_all.npz'))
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--order',type=int,default=6)
    p.add_argument('--step',type=float,default=.06)
    p.add_argument('--cutoff',type=float,default=100.)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    data = np.load(args.angular)
    projected, checks = project(data,args.sky/'stress_transfer.csv',args.order,
                                args.step,args.cutoff)
    print(checks,flush=True)
    ell = data['ell']
    nu = (2*ell+1).astype(float)
    archived = np.loadtxt(args.sky/'final_stress_spectra.csv',skiprows=1,delimiter=',')
    archived = archived[(archived[:,0]==1e8)&(archived[:,1]<=200)]
    err = np.max(abs(archived[:,2]-projected[3,:,2]/projected[0,:,2]))
    checks['max_abs_BB_fraction_error_vs_archived_at_1e8'] = float(err)
    print('BB check',err,flush=True)
    (args.output/'projection_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    with (args.output/'joint.csv').open('w',newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['alpha','q_c','r','D_BB','D_TT_EE_TE','D_all','power_BB','power_all'])
        for i,(alpha,knee) in enumerate(PAIR):
            for r in [.001,.01,.036]:
                alt, null = projected[1+2*i:3+2*i]*(r/.01) + data['scalar'][None,:,:]
                ratios = pair_ratios(alt, null)
                Dbb = divergence(ratios[:,0],nu)
                Dte = sum(divergence(x,nu) for x in ratios[:,1:].T)
                pbb = pair_power(ratios[:,0],nu)
                pfull = pair_power(ratios.ravel(),np.repeat(nu,3))
                row = [alpha,knee,r,Dbb,Dte,Dbb+Dte,pbb,pfull]
                print(row,flush=True)
                wr.writerow(row)


if __name__=='__main__':
    main()
