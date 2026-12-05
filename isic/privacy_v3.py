"""v3 privacy accounting.

Gaussian with Poisson-sampled mini-batches (standard DP-SGD): each step every
record of a hospital is used with probability q, the clipped gradient SUM gets
Gaussian noise with std sigma * C. Accounted with the RDP accountant of the
Opacus library (Mironov, Talwar & Zhang 2019, "Renyi DP of the sampled
Gaussian mechanism"), composed over all steps, converted to (eps, delta).

Full-batch steps (q = 1, used for Laplace and the no-noise reference) use the
v2 accountant in privacy.py, unchanged.

check_accounting.py compares both against Google's dp-accounting library.
"""
import math

import numpy as np

from isic import privacy

try:
    from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install opacus  (needed for the v3 Gaussian accountant)") from e

ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [80, 96, 128, 160, 192, 256]


def epsilon(mechanism, sigma, steps, delta, q=1.0):
    """Total epsilon of one hospital after `steps` noisy steps."""
    if mechanism == "gaussian" and q < 1.0:
        if sigma <= 0:
            return float("inf")
        rdp = compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=ORDERS)
        eps, _ = get_privacy_spent(orders=ORDERS, rdp=rdp, delta=delta)
        return float(eps) if np.isfinite(eps) else float("inf")
    return privacy.epsilon(mechanism, sigma, steps, delta)


def calibrate(mechanism, target_eps, steps, delta, q=1.0, lo=1e-2, hi=1e5, iters=100):
    """Smallest noise multiplier sigma with total epsilon <= target_eps."""
    if not math.isfinite(target_eps):
        return 0.0
    if mechanism != "gaussian" or q >= 1.0:
        return privacy.calibrate(mechanism, target_eps, steps, delta)
    for _ in range(iters):  # bisection on a log scale; eps falls as sigma grows
        mid = math.sqrt(lo * hi)
        if epsilon(mechanism, mid, steps, delta, q) > target_eps:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-5:
            break
    return hi
