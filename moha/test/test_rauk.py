"""Test the default atom parameters of the rauk module."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import constants

from moha import HamHuck

EV_H = constants.value("electron volt-hartree relationship")
ALPHA_C, BETA_C = -0.414, -0.0533


def rauk_alpha(h_x):
    """On-site energy of a heteroatom in the Rauk parameterization."""
    return ALPHA_C + h_x * abs(BETA_C)


def one_body(connectivity):
    """Return the dense spatial one-body integral of a Huckel model."""
    ham = HamHuck(connectivity=connectivity)
    return np.asarray(ham.generate_one_body_integral(
        basis="spatial basis", dense=True))


@pytest.mark.parametrize(
    "connectivity, expected_diag",
    [
        # integer bond orders: alpha_X = alpha_C + h_X |beta_C|
        ([("C1", "N2(2)", 1)], [ALPHA_C, rauk_alpha(-0.51)]),
        ([("N1(2)", "C2", 1)], [rauk_alpha(-0.51), ALPHA_C]),
        # O never appears as the first atom of a bond
        ([("C1", "O2(1)", 1), ("C3", "O2(1)", 1)],
         [ALPHA_C, rauk_alpha(-0.97), ALPHA_C]),
        # bond distances: alpha_X = -IP_X
        ([("C1", "N2", 1.34, "pi")], [-11.2603 * EV_H, -14.5341 * EV_H]),
        ([("N1", "C2", 1.34, "pi")], [-14.5341 * EV_H, -11.2603 * EV_H]),
    ],
)
def test_default_onsite_parameters(connectivity, expected_diag):
    """Every atom gets its default on-site energy, whatever its position."""
    assert_allclose(np.diag(one_body(connectivity)), expected_diag)


def test_bond_order_does_not_matter():
    """Writing a bond as (X, Y) or (Y, X) gives the same Hamiltonian."""
    ring = [("C1", "C2", 1), ("C2", "C3", 1), ("C3", "C4", 1),
            ("C4", "C5", 1), ("C5", "N6(2)", 1), ("N6(2)", "C1", 1)]
    flipped = ring[:-1] + [("C1", "N6(2)", 1)]
    assert_allclose(one_body(ring), one_body(flipped))


@pytest.mark.parametrize(
    "bond, message",
    [
        # the type of N is missing
        (("C1", "N2", 1), "Unknown atom type 'N'"),
        # types belong to integer bond orders, not to distances
        (("C1", "N2(2)", 1.34, "pi"), "Unknown element 'N2'"),
    ],
)
def test_unknown_atom(bond, message):
    """An atom without default parameters is named in the error."""
    with pytest.raises(ValueError, match=message):
        one_body([bond])
