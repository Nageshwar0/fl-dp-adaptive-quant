"""Privacy accounting for Laplace and Gaussian noise.

Both mechanisms add noise to the SUM of clipped per-example gradients in
every local step. With add/remove-one-record neighbours the sum changes by at
most the clipping bound C (L1 norm for Laplace, L2 norm for Gaussian), so the
noise is written as  scale = sigma * C  and only sigma matters for privacy.

A client takes K full-batch steps over the whole run (rounds x local epochs).
We compose the K steps with Renyi DP (RDP) and convert to (epsilon, delta).
No subsampling amplification is used, for either mechanism, so the
comparison is fair and conservative.

References
  Mironov, "Renyi differential privacy", CSF 2017 (Gaussian and Laplace RDP).
  Balle et al., "Hypothesis testing interpretations and Renyi DP",
  AISTATS 2020 (RDP to (eps, delta) conversion used below).
"""
import math

import numpy as np

ALPHAS = np.concatenate([np.linspace(1.01, 1.99, 50), np.arange(2, 64, 0.5),
                         np.arange(64, 1025, 8)])


def rdp_gaussian(sigma, alphas=ALPHAS):
    """RDP of one Gaussian step with L2 sensitivity 1 and noise std sigma."""
    return alphas / (2.0 * sigma ** 2)


def rdp_laplace(b, alphas=ALPHAS):
    """RDP of one Laplace step with L1 sensitivity 1 and scale b.

    Mironov (2017), Proposition 6. For vector outputs with L1 sensitivity 1
    the worst case puts the whole shift on one coordinate, so the scalar
    formula is an upper bound for the vector mechanism.
    """
    a = alphas
    # log of: a/(2a-1) exp((a-1)/b) + (a-1)/(2a-1) exp(-a/b), computed stably
    t1 = np.log(a / (2 * a - 1)) + (a - 1) / b
    t2 = np.log((a - 1) / (2 * a - 1)) - a / b
    m = np.maximum(t1, t2)
    return (m + np.log(np.exp(t1 - m) + np.exp(t2 - m))) / (a - 1)


def rdp_to_eps(rdp, delta, alphas=ALPHAS):
    """Convert an RDP curve to (eps, delta)-DP (Balle et al. 2020)."""
    eps = rdp + np.log((alphas - 1) / alphas) - (np.log(delta) + np.log(alphas)) / (alphas - 1)
    return float(np.max([0.0, np.min(eps)]))


def epsilon(mechanism, sigma, steps, delta):
    """Total epsilon after `steps` noisy steps with noise multiplier sigma."""
    if mechanism == "gaussian":
        return rdp_to_eps(steps * rdp_gaussian(sigma), delta)
    if mechanism == "laplace":
        eps_rdp = rdp_to_eps(steps * rdp_laplace(sigma), delta)
        eps_pure = steps / sigma  # basic composition of pure eps-DP steps
        return min(eps_rdp, eps_pure)
    raise ValueError(mechanism)


def calibrate(mechanism, target_eps, steps, delta, lo=1e-3, hi=1e6, iters=200):
    """Smallest noise multiplier sigma that gives total epsilon <= target_eps."""
    if not math.isfinite(target_eps):
        return 0.0
    for _ in range(iters):  # bisection on log scale; eps decreases with sigma
        mid = math.sqrt(lo * hi)
        if epsilon(mechanism, mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-6:
            break
    return hi
