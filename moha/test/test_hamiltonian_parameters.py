import numpy as np
from numpy.testing import assert_allclose

from moha.hamiltonians import HamHub, HamPPP


def test_ppp_uses_single_custom_parameter_for_heteronuclear_connectivity():
    connectivity = [("C1", "N2(2)", 1)]
    cases = [
        ({"alpha": -0.5}, -0.5, -0.0533),
        ({"beta": -0.1}, -0.414, -0.1),
        ({"alpha": -0.5, "beta": -0.1}, -0.5, -0.1),
    ]
    for kwargs, alpha, beta in cases:
        ham = HamPPP(connectivity, **kwargs)
        one_body = np.asarray(
            ham.generate_one_body_integral(basis="spatial basis", dense=True)
        )
        assert_allclose(np.diag(one_body), [alpha, alpha])
        assert_allclose(one_body[0, 1], beta)
        assert_allclose(one_body[1, 0], beta)


def test_hub_uses_single_custom_parameter_for_heteronuclear_connectivity():
    ham = HamHub([("C1", "N2(2)", 1)], alpha=-0.5)
    one_body = np.asarray(
        ham.generate_one_body_integral(basis="spatial basis", dense=True)
    )
    assert_allclose(np.diag(one_body), [-0.5, -0.5])
