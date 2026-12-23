"""Test the Pariser-Parr parameters."""

from moha import HamHuck
from numpy.testing import assert_allclose


def test_bonds_of_the_same_type_keep_their_distance():
    """Each bond gets the beta of its own distance."""
    def hopping(connectivity):
        ham = HamHuck(connectivity)
        return ham.generate_one_body_integral("spatial basis", dense=True)

    short, long, c_o = 2.5, 2.8, 2.3
    h = hopping([("C1", "C2", short, "pi"),
                 ("C2", "C3", long, "pi"),
                 ("O4", "C3", c_o, "pi")])

    # the same bonds in molecules with only one C-C bond
    for site, dist in ((0, short), (1, long)):
        ref = hopping([("C1", "C2", dist, "pi"), ("O3", "C2", c_o, "pi")])
        assert_allclose(h[site, site + 1], ref[0, 1])
        assert_allclose(h[site + 1, site], ref[0, 1])
        assert_allclose(h[2, 3], ref[1, 2])
    assert abs(h[0, 1]) > abs(h[1, 2])
