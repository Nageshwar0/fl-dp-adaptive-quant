"""v3: check our epsilon values against Google's dp-accounting library.

For every kind of setting we use (Gaussian with Poisson sampling, Gaussian
full batch, Laplace full batch) we calibrate sigma with OUR code for a target
epsilon, then ask dp-accounting (RDP and PLD accountants) for the epsilon of
the same mechanism. Our value must not be smaller than the library's RDP
value by more than 3% (that would mean our accounting is too optimistic).
The PLD accountant is tighter, so it usually reports a smaller epsilon.

    python -m isic.check_accounting --out /kaggle/working/v3_step3/accounting_check.json
"""
import argparse
import json
import os

import dp_accounting
from dp_accounting import dp_event

from isic.privacy_v3 import ORDERS, calibrate, epsilon

DELTA = 1e-5


def library_eps(mech, sigma, steps, q):
    if mech == "gaussian":
        base = dp_event.GaussianDpEvent(sigma)
    else:
        base = dp_event.LaplaceDpEvent(sigma)
    ev = dp_event.PoissonSampledDpEvent(q, base) if q < 1.0 else base
    ev = dp_event.SelfComposedDpEvent(ev, steps)
    out = {}
    for name, make in [("rdp", lambda: dp_accounting.rdp.RdpAccountant(ORDERS)),
                       ("pld", lambda: dp_accounting.pld.PLDAccountant())]:
        try:
            acc = make()
            acc.compose(ev)
            out[name] = float(acc.get_epsilon(DELTA))
        except Exception as e:  # an accountant may not support an event type
            out[name] = None
            out[name + "_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    cases = []
    for target in [1.0, 2.0, 5.0, 10.0]:
        for q, steps in [(0.05, 1000), (0.1, 500), (0.25, 500)]:
            cases.append(("gaussian", target, steps, q))
        cases.append(("gaussian", target, 500, 1.0))
        for steps in [30, 100]:
            cases.append(("laplace", target, steps, 1.0))

    rows, worst = [], 0.0
    print(f"{'mechanism':9s} {'target':>6s} {'q':>5s} {'steps':>5s} {'sigma':>9s} "
          f"{'ours':>8s} {'lib RDP':>8s} {'lib PLD':>8s}")
    for mech, target, steps, q in cases:
        sigma = calibrate(mech, target, steps, DELTA, q)
        ours = epsilon(mech, sigma, steps, DELTA, q)
        lib = library_eps(mech, sigma, steps, q)
        ref = lib["rdp"] if lib["rdp"] is not None else lib["pld"]
        gap = (ref - ours) / ref if ref else 0.0   # > 0 means ours is smaller (optimistic)
        worst = max(worst, gap)
        rows.append(dict(mechanism=mech, target=target, q=q, steps=steps, sigma=sigma,
                         eps_ours=ours, **{f"eps_lib_{k}": v for k, v in lib.items()},
                         optimistic_gap=gap))
        f = lambda v: f"{v:8.3f}" if isinstance(v, float) else f"{'n/a':>8s}"
        print(f"{mech:9s} {target:6g} {q:5g} {steps:5d} {sigma:9.4g} {f(ours)} {f(lib['rdp'])} {f(lib['pld'])}")
        for k in ("rdp_error", "pld_error"):
            if k in lib:
                print("   ", k, lib[k])

    ok = worst <= 0.03
    json.dump({"delta": DELTA, "rows": rows, "worst_optimistic_gap": worst, "passed": ok},
              open(args.out, "w"), indent=1)
    print(f"\nworst case: ours below the library by {100 * worst:.2f}%  ->  {'PASSED' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("Accounting check FAILED: our epsilon is too optimistic. Stop and report.")


if __name__ == "__main__":
    main()
