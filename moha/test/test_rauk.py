"""Test the default atom parameters of the rauk module."""

import numpy as np
import pytest

from moha import HamHuck


@pytest.mark.parametrize(
    "bond, other_bond",
    [
        (("C1", "N2(2)", 1), ("N1(2)", "C2", 1)),
        (("C1", "N2", 1.34, "pi"), ("N1", "C2", 1.34, "pi")),
    ],
)
def test_heteronuclear_bond_order(bond, other_bond):
    """Both atoms of a bond get their own on-site parameter."""
    one_body = HamHuck(connectivity=[bond]).generate_one_body_integral(
        basis="spatial basis", dense=True)
    # the same molecule with the atoms numbered the other way round
    other = HamHuck(connectivity=[other_bond]).generate_one_body_integral(
        basis="spatial basis", dense=True)
    assert not np.isclose(one_body[0, 0], one_body[1, 1])
    assert np.allclose(one_body, other[::-1, ::-1])
