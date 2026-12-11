"""Validate the operating-power calculation with analytic, convolution and sampling checks."""
import json
import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2
from sky_power import DEFAULT_SIZE, operating_power


def convolution_cdf(x, a, b):
    return quad(lambda y: chi2.pdf(y, 5) * chi2.cdf((x-a*y)/b, 7), 0, x/a,
                epsabs=3e-13, epsrel=1e-11)[0]


def main():
    single = operating_power([2], [0.75])
    single_reference = chi2.cdf(chi2.ppf(DEFAULT_SIZE, 5)/0.75, 5)
    assert abs(single_reference-single.power) < 2e-14
    ratio = np.array([0.45, 0.75])
    result = operating_power([2,3], ratio)
    null_weights = (1/ratio - 1)/result.statistic_scale
    alt_weights = (1-ratio)/result.statistic_scale
    critical = result.critical_statistic
    p0 = convolution_cdf(critical, *null_weights)
    p1 = convolution_cdf(critical, *alt_weights)
    assert max(abs(p0-DEFAULT_SIZE), abs(p1-result.power)) < 4e-9
    n = 2000000
    seed = 1729
    rng = np.random.default_rng(seed)
    hits = np.zeros(2, dtype=int)
    for start in range(0,n,50000):
        draw = rng.chisquare([5,7], size=(min(50000,n-start),2))
        for i, w in enumerate([null_weights,alt_weights]):
            hits[i] += np.count_nonzero(draw@w <= critical)
    probability = hits/n
    stderr = np.sqrt(probability*(1-probability)/n)
    assert np.all(np.abs(probability-[p0,p1]) < 4*stderr)
    print(json.dumps({"single_quadrupole_ratio":0.75,"size":DEFAULT_SIZE,
                      "quadrupole_exact_power":single_reference,
                      "two_multipole_ratios":ratio.tolist(),
                      "cdf_by_inversion":[DEFAULT_SIZE,result.power],"cdf_by_convolution":[p0,p1],
                      "monte_carlo_size_power":probability.tolist(),"mc_standard_error":stderr.tolist(),
                      "simulated_skies":n,"seed":seed},indent=2))


if __name__ == "__main__":
    main()
