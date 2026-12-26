"""Boussinesq with the transfer path method (examples/boussinesq_tpm.py)."""

import sys
from math import log2
from pathlib import Path

import pytest
from ngsolve.meshes import MakeStructured2DMesh

from ngstpm import unfitted_domain

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import boussinesq_tpm as example  # noqa: E402


def test_same_numbers_as_the_paper_runs():
    """bq_tpm.py --k 1 --hs 0.125 --mesh carved."""
    mesh = MakeStructured2DMesh(quads=False, nx=8, ny=8)
    e = example.errors(1 / 8, 1, (mesh, unfitted_domain(mesh, example.disk())[0]))
    assert e["it"] == 12
    assert [e[c] for c in ("sigma", "u", "zeta", "theta")] == pytest.approx([3.745, 0.3375, 0.2459, 0.01893], rel=5e-4)


@pytest.mark.parametrize("k", [0, 1])
def test_order_on_universal_meshes(k):
    a, b = example.errors(1 / 8, k), example.errors(1 / 16, k)
    for c in ("u", "zeta", "theta"):
        assert log2(a[c] / b[c]) > k + 0.8
    assert log2(a["sigma"] / b["sigma"]) > k + 0.4                # 1.8 between 1/16 and 1/32 for k = 1


def test_transfer_is_needed_for_k_2():
    assert example.errors(1 / 8, 2, transfer=False)["u"] > 5 * example.errors(1 / 8, 2)["u"]
