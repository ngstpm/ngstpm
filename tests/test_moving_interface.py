"""examples/moving_interface.py: orders in space and time with Gamma moving, material at rest or moving."""

import sys
from math import log
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import moving_interface as example  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:universal meshes")
T = 0.5


def errors(gamma, h, k, steps, **options):
    return example.errors(example.evolve(gamma, h, k, steps, T, **options), T)


@pytest.mark.parametrize("k, limits", [(1, (6e-3, 2e-2, 5e-3, 8e-3)), (3, (3e-6, 8e-6, 2e-6, 3e-6))])
def test_material_at_rest(k, limits):
    """At the level of numpy runs with another code (k = 1: 2.9e-3 9.6e-3 1.3e-3 2.0e-3; k = 3: 1.0e-6
    3.2e-6 3.2e-7 5.5e-7, on other backgrounds)."""
    assert all(e < limit for e, limit in zip(errors(example.crossing, 0.2, k, 10), limits))


@pytest.mark.parametrize("moving", [False, True])
def test_order_in_space(moving):
    rigid = example.Rigid()
    gamma, options = (rigid, dict(wind=rigid.wind, tau=2.0)) if moving else (example.crossing, {})
    coarse, fine = errors(gamma, 0.2, 2, 10, **options), errors(gamma, 0.14, 2, 14, **options)
    assert all(log(a / b) / log(0.2 / 0.14) > 2.4 for a, b in zip(coarse, fine))


@pytest.mark.parametrize("bdf", [1, 2])
def test_order_in_time(bdf):
    coarse, fine = (errors(example.crossing, 0.2, 3, n, bdf=bdf) for n in (5, 10))
    assert all(0.8 < log(a / b) / log(2) / bdf < 1.2 for a, b in zip(coarse, fine))
