"""Exact-law operating power for independent full-sky primary Gaussian B multipoles.

Use operating_power(ell, ratios) for predetermined tensor variance ratios. Equations
use central weighted chi-square laws and Imhof (1961), doi:10.1093/biomet/48.3-4.419.
The single- or equal-weight case uses the analytic scaled chi-square CDF.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm


DEFAULT_SIZE = float(norm.sf(3.0))


class ChiSquareSum:
    """Distribution of sum of independent positive weights times chi-square draws."""

    def __init__(self, weights, dof):
        weights, dof = np.broadcast_arrays(np.asarray(weights, float), np.asarray(dof, float))
        if np.any(weights < 0) or np.any(dof <= 0) or not np.all(np.isfinite(weights + dof)):
            raise ValueError("Weights must be nonnegative and degrees of freedom positive.")
        positive = weights > 0
        self.w = weights[positive]
        self.dof = dof[positive]
        if not self.w.size:
            raise ValueError("At least one positive weight is required.")
        self.mean = float(self.dof @ self.w)
        self.sd = float(np.sqrt(2 * (self.dof @ self.w**2)))
        self.scaled = self.w / self.sd
        self.df = float(self.dof.sum())
        self.single = bool(np.all(self.w == self.w[0]))

    def _negligible_tail(self, x, tolerance):
        # Laurent--Massart-type Chernoff bounds for a positive weighted chi-square.
        # These inexpensive bounds limit spurious oscillations far from the support.
        delta = x - self.mean
        if delta > 0:
            wmax = self.w.max()
            v = self.sd**2 / 2
            root_t = delta / (math.sqrt(v + 2*wmax*delta) + math.sqrt(v))
        else:
            root_t = -delta / (math.sqrt(2) * self.sd)
        if root_t**2 > -math.log(tolerance):
            return 1.0 if delta > 0 else 0.0
        return None

    def cdf(self, x, tolerance=2e-8):
        if x <= 0:
            return 0.0
        if self.single:
            return float(chi2.cdf(x / self.w[0], self.df))
        extreme = self._negligible_tail(x, tolerance / 10)
        if extreme is not None:
            return extreme
        z = (x - self.mean) / self.sd

        def integrand(t):
            if not t:
                return -z
            a = 2 * t * self.scaled
            log_amplitude = -0.25 * np.dot(self.dof, np.log1p(a*a))
            phase = -t*z + 0.5*np.dot(self.dof, np.arctan(a) - a)
            return math.exp(log_amplitude) * math.sin(phase) / t

        def absolute_tail_bound(t):
            # -d log|phi(t)| / d log(t) increases monotonically with t.
            a2 = (2*t*self.scaled)**2
            decay = 0.5*np.dot(self.dof, a2/(1 + a2))
            log_amplitude = -0.25*np.dot(self.dof, np.log1p(a2))
            return math.exp(log_amplitude) / (math.pi * decay)

        cutoff = 1.0
        while absolute_tail_bound(cutoff) > tolerance / 5:
            cutoff *= 2
        # Dyadic subintervals resolve the concentrated low-t integrand and prevent
        # a very long oscillatory tail from hiding the central range from QUADPACK.
        bounds = [0.0, 1.0]
        while bounds[-1] < cutoff:
            bounds.append(2*bounds[-1])
        value = 0.0
        for lo, hi in zip(bounds, bounds[1:]):
            piece, _ = quad(integrand, lo, hi, epsabs=tolerance/len(bounds), epsrel=1e-10,
                            limit=2000)
            value += piece
        return max(0.0, min(1.0, 0.5 - value / math.pi))

    def quantile(self, probability, tolerance=2e-8):
        if not 0 < probability < 1:
            raise ValueError("A quantile requires 0 < probability < 1.")
        if self.single:
            return float(self.w[0] * chi2.ppf(probability, self.df))
        hi = self.mean + 8*self.sd
        while self.cdf(hi, tolerance) < probability:
            hi *= 2
        return brentq(lambda x: self.cdf(x, tolerance) - probability, 0.0, hi,
                      xtol=max(1e-14*self.sd, np.finfo(float).tiny), rtol=2e-12)


@dataclass
class TestPower:
    size: float
    power: float
    divergence: float
    critical_statistic: float
    statistic_scale: float


def operating_power(ell, ratios, size=DEFAULT_SIZE, tolerance=2e-8):
    """Neyman--Pearson power at fixed size for a pre-specified pure suppression.

    Under the null the rejection statistic is sum (R_l^-1-1) chi2_{2l+1}.
    Under the alternative it is sum (1-R_l) chi2_{2l+1}. Reject in the lower
    tail. The returned critical statistic uses weights divided by statistic_scale.
    """
    ell, ratios = np.broadcast_arrays(np.asarray(ell, int), np.asarray(ratios, float))
    if np.any((ratios <= 0) | (ratios > 1+1e-10)) or np.any(ell < 2):
        raise ValueError("The calculation requires 0 < C_alt/C_null <= 1 and ell >= 2.")
    ratio = np.minimum(1, ratios)
    dof = (2*ell + 1).astype(float)
    delta = 1.0 - ratio
    kl = 0.5*np.dot(dof, -delta - np.log1p(-delta))
    # For highly suppressed modes on floating-point roundoff, use direct log R.
    if np.any(delta >= 1):
        kl = 0.5*np.dot(dof, ratio - 1 - np.log(ratio))
    a0 = delta / ratio
    scale = float(a0.max())
    if scale == 0:
        return TestPower(size, size, float(kl), 0.0, scale)
    calibrated = ChiSquareSum(a0 / scale, dof)
    alternative = ChiSquareSum(delta / scale, dof)
    critical = calibrated.quantile(size, tolerance)
    power = alternative.cdf(critical, tolerance)
    return TestPower(size, power, float(kl), critical, scale)
