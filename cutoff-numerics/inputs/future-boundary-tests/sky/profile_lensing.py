"""Ensemble KL distance to a freely normalized tensor null on a Gaussian BB sky.

Run from the manuscript sky directory with angular_final.npz and stress_transfer.csv.
All amplitudes g apply to the unmodified primordial tensor spectrum in the null.
The alternative tensor amplitude r remains fixed. Lensing covariance is unchanged.
"""
import argparse
import csv
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from project_sky import Projection, kl


def amplitudes(response, lens_to_signal, ell):
    """Return fixed and minimized KL plus minimizing g, checking the score."""
    nu = 2 * ell + 1
    d = lens_to_signal

    def objective(g):
        # Compute the small fractional difference directly before taking log1p.
        delta = (response - g) / (g + d)
        return 0.5 * np.dot(nu, delta - np.log1p(delta))

    def score(g):
        return 0.5 * np.dot(nu, (g - response) / (g + d)**2)

    # The score has definite sign outside [min(response),max(response)].
    lo, hi = float(response.min()), float(response.max())
    if lo == hi:
        return objective(1.0), 0.0, lo
    if np.all(d == 0):
        gain = np.average(response, weights=nu)
    else:
        # Allow for multiple stationary points and check each candidate.
        grid = np.linspace(lo, hi, 129)
        scores = [score(value) for value in grid]
        roots = [brentq(score, x, y) for x, y, u, v
                 in zip(grid[:-1], grid[1:], scores[:-1], scores[1:]) if u*v < 0]
        gain = min([lo, hi, *roots], key=objective)
    free = objective(gain)
    second = minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                             options={"xatol": 1e-12})
    if not np.isclose(free, min(objective(lo), objective(hi), second.fun),
                      rtol=1e-8, atol=2e-12):
        raise ArithmeticError("Independent amplitude minimizations disagree")
    null_check = kl((response+d)/(1+d), ell)
    if not np.isclose(objective(1), null_check, rtol=1e-8, atol=2e-12):
        raise ArithmeticError("Direct ratio and fractional forms of KL disagree")
    return objective(1), free, gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angular", default="angular_final.npz")
    parser.add_argument("--endpoint", default="stress_transfer.csv")
    parser.add_argument("--output", default="profile_lensing.csv")
    args = parser.parse_args()
    proj = Projection(args.angular, args.endpoint, cutoff=100, order=6, max_step=.06)
    mask = proj.ell <= 200
    ell = proj.ell[mask]
    if not np.all(proj.lens[mask] > 0):
        raise ValueError("Supply the CAMB transfer including scalar lensing.")
    @lru_cache(None)
    def response(log_alpha):
        return proj.ratios(10.**log_alpha)[mask]
    rows = []
    for r, lens in [(0.01,0), (.01,1), (.001,1), (.0001,1)]:
        d = lens * proj.lens[mask] / (proj.bb[mask] * r/.01)
        @lru_cache(None)
        def result(log_alpha):
            return amplitudes(response(log_alpha), d, ell)
        # A profiled distance need not increase with alpha. Refine every interior
        # peak on a dense log grid, then bound the entire continuum between nodes.
        logs = np.linspace(0.,8.,161)
        sampled = np.array([result(x)[1] for x in logs])
        peaks = [(sampled[0], logs[0]), (sampled[-1], logs[-1])]
        for i in range(1,len(logs)-1):
            if sampled[i] >= max(sampled[i-1],sampled[i+1]):
                peak = minimize_scalar(lambda x:-result(x)[1],
                                       bounds=(logs[i-1],logs[i+1]),method="bounded",
                                       options={"xatol":1e-9})
                peaks.append((-peak.fun,peak.x))
        maximum, max_log_alpha = max(peaks)
        # F_l(a) decreases with a since the projection kernel is nonnegative.
        # At any fixed trial g each multipole's KL is convex in F_l. Thus its
        # maximal contribution on an interval is bounded by its two endpoint
        # values. The infimum over g cannot exceed the value at the trial g.
        nu = 2 * ell + 1
        upper = 0.
        for a,b in zip(logs[:-1],logs[1:]):
            trial_g = (result(a)[2]+result(b)[2])/2
            endpoints = (np.vstack([response(a),response(b)])-trial_g)/(trial_g+d)
            assert np.all(endpoints[1] <= endpoints[0]+2e-14)
            pieces = .5 * nu * (endpoints - np.log1p(endpoints))
            upper = max(upper, pieces.max(axis=0).sum())
        assert upper >= maximum - 1e-10
        effective_modes = np.sum(nu/(1+d)**2)
        crossings = []
        for index in [0,1]:
            offset = lambda x: result(x)[index] - 4.5
            vals = np.array([offset(x) for x in logs])
            brackets = np.flatnonzero((vals[:-1]<0)&(vals[1:]>=0))
            if len(brackets)>1:
                raise ArithmeticError("Unexpected multiple upward crossings")
            crossings.append(brentq(offset, logs[brackets[0]], logs[brackets[0]+1])
                             if len(brackets) else None)
        fixed, prof = crossings
        if prof is None and upper >= 4.5:
            raise ArithmeticError("An unbracketed 4.5-nat crossing needs finer resolution.")
        top = result(8.)
        rows.append([r,lens,200,
                     10.**fixed if fixed is not None else None,
                     10.**prof if prof is not None else None,
                     (10.**(prof-fixed)-1)*100 if prof is not None and fixed is not None else None,
                     result(prof)[2] if prof is not None else None,
                     top[0],top[1],top[2],10.**max_log_alpha,maximum,upper,effective_modes,
                     np.sqrt(2/effective_modes)])
    with open(args.output, "w", newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["r","lensing_fraction","ellmax","alpha_D4p5_fixed",
                         "alpha_D4p5_profiled","crossing_shift_percent","g_at_profiled_crossing",
                         "D_fixed_at_1e8","D_profiled_at_1e8","g_at_1e8",
                         "alpha_at_profiled_max","D_profiled_max","D_profiled_global_upper_bound",
                         "effective_tensor_modes_at_null","null_local_fisher_sigma_log_r"])
        writer.writerows(rows)


if __name__=="__main__":
    main()
