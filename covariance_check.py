"""Check Gaussian endpoint conditioning in two finite-dimensional examples.

Run `python covariance_check.py > covariance_check.json`. Requires NumPy.
All random variables and epochs in these examples are dimensionless.
"""

import json

import numpy as np


SEED = 20261210
SAMPLE_SIZE = 400_000


def weighted_second_moment(first, second, weights, exact):
    """Return an importance estimate and its asymptotic Monte Carlo SE.

    These zero-mean examples let us use E[XY] directly. The self-normalized
    ratio estimate has influence proportional to w * (XY - estimate).
    """
    products = first * second
    weight_sum = weights.sum()
    estimate = np.sum(weights * products) / weight_sum
    residual = weights * (products - estimate)
    correction = weights.size / (weights.size - 1)
    se = np.sqrt(correction * np.sum(residual**2)) / weight_sum
    return {
        "exact": float(exact),
        "estimate": float(estimate),
        "monte_carlo_se": float(se),
        "signed_error_in_mc_se": float((estimate - exact) / se),
    }


def main():
    generator = np.random.Generator(np.random.PCG64(SEED))
    latent = generator.standard_normal((SAMPLE_SIZE, 2))
    a, b = latent.T
    endpoint = a + b
    width_squared = 1.0
    weights = np.exp(-0.5 * endpoint**2 / width_squared)
    effective_size = weights.sum() ** 2 / np.sum(weights**2)

    # Four observations share two primordial amplitudes. The terminal epoch is
    # t=1 and X(t)=a+t*b. Both calculation routes use the same endpoint width.
    epochs = np.array([0.0, 0.25, 0.5, 0.75])
    transfer = np.column_stack((np.ones(epochs.size), epochs))
    end_response = np.array([1.0, 1.0])
    initial = np.eye(2)
    variance = end_response @ initial @ end_response + width_squared
    cross = transfer @ initial @ end_response
    before = transfer @ initial @ transfer.T
    decrement = np.outer(cross, cross) / variance
    conditional = before - decrement

    # Directly complete the square in the density of (a,b), then propagate it.
    initial_precision = np.eye(2) + np.outer(end_response, end_response) / width_squared
    effective_initial = np.linalg.inv(initial_precision)
    propagated = transfer @ effective_initial @ transfer.T
    np.testing.assert_allclose(conditional, propagated, rtol=0.0, atol=1e-14)

    # With independent, fixed-variance innovation b in the comparison model,
    # changing the primordial law of a cannot change Var(x1-x0)=Var(b)=1.
    x0, x1 = a, endpoint
    active_baseline = np.array([[1.0, 1.0], [1.0, 2.0]])
    active_cross = np.array([1.0, 2.0])
    active_conditional = active_baseline - np.outer(active_cross, active_cross) / 3.0
    difference = np.array([-1.0, 1.0])
    innovation_var = difference @ active_conditional @ difference
    innovation_x0_cov = difference @ active_conditional[:, 0]
    np.testing.assert_allclose([innovation_var, innovation_x0_cov], [2 / 3, -1 / 3])

    output = {
        "method": {
            "numpy_version_used": np.__version__,
            "generator": "numpy.random.Generator(PCG64)",
            "seed": SEED,
            "baseline_sample_size": SAMPLE_SIZE,
            "importance_weights": "exp(-(a+b)^2/2), common draws for both examples",
            "kish_effective_sample_size": float(effective_size),
            "mc_values": "Self-normalized weighted second moments about known zero means",
            "mc_se": "Influence-function SE of the self-normalized importance estimator",
        },
        "deterministic": {
            "data_epochs": epochs.tolist(),
            "terminal_epoch": 1.0,
            "effective_initial_covariance": effective_initial.tolist(),
            "rank_of_observation_covariance": int(np.linalg.matrix_rank(before)),
            "rank_of_endpoint_decrement": int(np.linalg.matrix_rank(decrement)),
            "terminally_weighted_observation_covariance": conditional.tolist(),
            "max_abs_error_forward_equivalence": float(np.max(np.abs(conditional - propagated))),
            "mc_cov_first_and_last_observations": weighted_second_moment(
                a, a + epochs[-1] * b, weights, conditional[0, -1]
            ),
        },
        "active_innovation": {
            "terminally_weighted_observation_covariance": active_conditional.tolist(),
            "baseline_innovation_variance_for_every_primordial_variance": 1.0,
            "mc_variance_initial": weighted_second_moment(x0, x0, weights, active_conditional[0, 0]),
            "mc_variance_innovation": weighted_second_moment(x1 - x0, x1 - x0, weights, innovation_var),
            "mc_cov_initial_innovation": weighted_second_moment(x0, x1 - x0, weights, innovation_x0_cov),
        },
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
