"""Pairwise rates h = 0.05 -> 0.025 of the extended traction closure (plan section 7.2),
elasticity and Stokes, k = 1, 2, circle R = 0.6 (problems of tests/test_extended_stress.py).
Not collected by pytest (about 4 minutes, peak about 3.7 GB); run it as

    python tests/rates_extended_stress.py

Prints the errors at h = 0.025 with the rates and asserts sigma, p, u >= k + 0.8 (the
rotation is printed only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_extended_stress import rate_pair  # noqa: E402

REFERENCE = {("stokes", 1): "2.03 2.03 2.02 | 1.56", ("stokes", 2): "3.12 3.18 3.06 | 2.98",
             ("elasticity", 1): "2.04 2.02 | 1.44", ("elasticity", 2): "3.09 3.05 | 3.11"}

if __name__ == "__main__":
    bad = []
    for problem in ("elasticity", "stokes"):
        for k in (1, 2):
            r, _ = rate_pair(problem, k, (0.05, 0.025))
            print(f"{problem:10s} k={k}: " + ", ".join(f"{nm} {e:.3e} ({q:.2f})" for nm, (e, q) in r.items())
                  + f"   [prototype: {REFERENCE[problem, k]}]", flush=True)
            bad += [(problem, k, nm, q) for nm, (_, q) in r.items() if nm != "gamma" and q < k + 0.8]
    assert not bad, bad
