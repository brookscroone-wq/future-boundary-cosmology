"""Power ceilings against a family of nuisance models on an ideal full sky.

Each admissible null yields an exact upper bound for tests with uniform size.
The interval enclosure uses independent Gaussian degradation on each multipole.
See README.md for details and assumptions.
"""
import argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre, ndtr

SIZE = ndtr(-3.0)
HERE = Path(__file__).resolve().parent


@lru_cache(None)
def quad_rule(order):
    return roots_legendre(order)


class SignedLaw:
    """Centered, standardized signed chi-square sum plus optional Gaussian."""
    def __init__(self, weights, dof, gaussian_sd=0.0, order=48, tail_tol=2e-11):
        self.mean = np.dot(weights, dof)
        self.std = np.sqrt(2 * np.dot(weights**2, dof) + gaussian_sd**2)
        scaled = weights / self.std
        sigma = gaussian_sd / self.std
        nodes, weights_q = quad_rule(order)
        intervals = []
        right = 1.
        left = 0.
        for _ in range(24):
            # dyadic intervals resolve the central region, longer intervals split
            # further where useful because the inversion kernel oscillates.
            n = max(1, int(np.ceil((right-left) / 3)))
            intervals.extend(np.linspace(left, right, n + 1)[:-1])
            a2 = (2 * right * scaled)**2
            decay = .5 * dof @ (a2 / (1 + a2)) + (sigma * right)**2
            logamp = -.25 * dof @ np.log1p(a2) - .5*(sigma * right)**2
            if np.exp(logamp) / (np.pi * decay) < tail_tol:
                intervals.append(right)
                break
            left, right = right, 2 * right
        else:
            raise ArithmeticError("No Fourier tail cutoff")
        edges = np.asarray(intervals)
        half = np.diff(edges)[:, None] / 2
        t = (edges[:-1, None] + half*(1 + nodes)).ravel()
        w = (half * weights_q).ravel()
        a = 2 * t[:, None] * scaled[None, :]
        self.phase = .5 * (np.arctan(a) - a) @ dof
        self.mass = w * np.exp(-.25*np.log1p(a*a) @ dof - .5*(sigma*t)**2) / (np.pi*t)
        self.t = t

    def cdf_z(self, z):
        return .5 - self.mass @ np.sin(self.phase - self.t*z)


def pair_power(ratio, nu, aux_delta=0., order=48):
    """Optimal rejection probability for a given simple pair at size SIZE."""
    ratio, nu = np.broadcast_arrays(np.asarray(ratio, dtype=float), np.asarray(nu, dtype=float))
    if np.any(~np.isfinite(ratio + nu)) or np.any(ratio <= 0) or np.any(nu <= 0):
        raise ValueError("Variance ratios and multiplicities must be finite and positive")
    informative = ratio != 1.
    ratio, nu = ratio[informative], nu[informative]
    if not len(ratio):
        return float(ndtr(abs(aux_delta)-3.))
    truth = 1 - ratio
    null = truth / ratio
    noise = 2 * abs(aux_delta)
    p0 = SignedLaw(null, nu, noise, order=order)
    p1 = SignedLaw(truth, nu, noise, order=order)
    # The auxiliary measurement contributes a mean of +/- delta^2 to
    # the statistic -2 log(P1/P0), and adds a variance of 4 delta^2.
    z0 = brentq(lambda z:p0.cdf_z(z) - SIZE, -11., 0., xtol=5e-12)
    difference = np.dot((1-ratio)**2 / ratio, nu)
    z1 = (difference + z0*p0.std + 2*aux_delta**2) / p1.std
    if z1 > 7:
        return 1.  # loose safe upper bound, used only for essentially perfect tests
    out = p1.cdf_z(z1)
    if not 0 <= out <= 1 + 1e-8:
        raise ArithmeticError((z0,z1,out))
    return min(1., out)


def best_fixed_null(signal, shape, noise, nu):
    """Find an admissible amplitude by minimizing KL. Global optimality unnecessary."""
    def distance(gain):
        x = (signal - gain*shape) / (noise + gain*shape)
        return .5 * nu @ (x - np.log1p(x))
    if np.all(noise == 0):
        g = np.average(signal/shape, weights=nu)
    else:
        lo, hi = np.min(signal/shape), np.max(signal/shape)
        result = minimize_scalar(distance, bounds=(lo, hi), method="bounded",
                                 options={"xatol":1e-11})
        g = result.x
    return distance(g), g


def enclosing_pair(lower, upper, nu):
    """Produce a Gaussian experiment dominating all ratios in the interval."""
    assert np.all(upper >= lower - 3e-13)
    suppressed = lower < 1.
    enhanced = upper > 1.
    return (np.r_[lower[suppressed], upper[enhanced]],
            np.r_[nu[suppressed], nu[enhanced]])


def read_inputs(sky):
    grid = np.loadtxt(sky / "scan_templates.csv", delimiter=",", skiprows=1)
    spectra = np.loadtxt(sky / "final_stress_spectra.csv", delimiter=",", skiprows=1)[:199]
    assert np.array_equal(spectra[:,1], np.arange(2,201))
    assert np.allclose(grid[0,1:], spectra[:,2])
    assert np.all(np.diff(grid[:,1:], axis=0) < 3.e-13)
    return grid[:,0], grid[:,1:], 2*spectra[:,1]+1, spectra[:,3], spectra[:,4]


def ceiling_over_intervals(grid, templates, nu, noise, order, null_shapes):
    data = []
    for i in range(len(grid)-1):
        current = (templates[i]+templates[i+1])/2.
        candidates=[]
        for tau,width,shape,cost in null_shapes:
            kl,g = best_fixed_null(current, shape, noise, nu)
            candidates.append((kl + cost**2/2, tau,width,g,shape,cost))
        distance, tau,width,g,shape,cost = min(candidates, key=lambda row:row[0])
        ratios = (templates[i:i+2]+noise) / (g*shape + noise)
        edge_pair, dfs = enclosing_pair(ratios[1],ratios[0],nu)
        power = pair_power(edge_pair, dfs, cost, order)
        data.append([grid[i],grid[i+1],tau,width,g,distance,power])
    return np.asarray(data)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--sky",type=Path,required=True)
    args.add_argument("--order",type=int,default=48)
    args.add_argument("--output",type=Path,default=HERE)
    args.add_argument("--histories",type=Path,default=HERE/"histories.csv")
    args.add_argument("--amplitude-only",action="store_true")
    options = args.parse_args()
    out = options.output
    out.mkdir(parents=True, exist_ok=True)
    grid, templates, nu, s, lens = read_inputs(options.sky)
    baseline = [(.054,.5,np.ones_like(nu),0.)]
    cases = {"amplitude":baseline}
    noise = lens / (.1*s)  # amplitude r=.001, no delensing
    if not options.amplitude_only:
        h = np.loadtxt(options.histories,delimiter=",",skiprows=1)
        assert np.allclose(h[0,3:], s,rtol=3e-5,atol=0.)
        for name,sigma in [('amplitude_tau',np.inf),('amplitude_tau_aux007',.007)]:
            cases[name] = [(tau,dz,np.asarray(spectrum)/s,(tau-.054)/sigma)
                           for tau,dz,_,*spectrum in h if tau in (.047, .054, .061) and dz == .5]
            assert len(cases[name]) == 3
    for name,nulls in cases.items():
        rows = ceiling_over_intervals(grid,templates,nu,noise,options.order,nulls)
        print(name, rows[np.argmax(rows[:,-1])], flush=True)
        np.savetxt(out/f"interval_{name}.csv",rows,delimiter=",",fmt="%.13g",
                   header="log10alpha_lo,log10alpha_hi,tau,dz,g,midpoint_diagnostic_KL,power_ceiling",
                   comments="")


if __name__ == "__main__":
    main()
