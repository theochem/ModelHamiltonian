import numpy as np
from numpy.testing import assert_allclose, assert_equal
from moha import *


def test_heisenberg_0():
    r"""Test the Heisenberg model 0 electron integral."""
    n_sites = 8
    J_xy = np.random.rand()
    J_z = np.random.rand()
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    ham = HamHeisenberg(J_eq=J_xy, J_ax=J_z, mu=0, connectivity=connectivity)
    e0 = ham.generate_zero_body_integral()
    assert_allclose(e0, J_z / 4 * n_sites)


def test_heisenberg_1():
    r"""Test the Heisenberg model 1 electron integral."""
    n_sites = 8
    J_xy = np.random.rand()
    J_z = np.random.rand()
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    h_exact = np.zeros((n_sites, n_sites))

    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0

        h_exact[i, i] = -J_z / 2

    ham = HamHeisenberg(J_eq=J_xy, J_ax=J_z, mu=0, connectivity=connectivity)
    h = ham.generate_one_body_integral(basis='spatial basis', dense=True)
    assert_allclose(h, h_exact)


def test_heisenberg_2():
    r"""Test the Heisenberg model 2 electron integral."""
    n_sites = 8
    J_xy = np.random.rand()
    J_z = np.random.rand()
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    v_exact = np.zeros((n_sites, n_sites, n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0

        v_exact[j, j, i, i] = J_z / 4
        v_exact[i, i, j, j] = J_z / 4

        v_exact[j, i, j, i] = J_xy / 2
        v_exact[i, j, i, j] = J_xy / 2

    ham = HamHeisenberg(J_eq=J_xy, J_ax=J_z, mu=0, connectivity=connectivity)
    v = ham.generate_two_body_integral(basis='spatial basis',
                                       dense=True,
                                       sym=4)
    # convert to chemists notation
    v = np.transpose(v, (0, 2, 1, 3))
    assert_allclose(v, v_exact)


def test_heisenberg_2_spin():
    r"""Test the Heisenberg model 2 electron integral."""
    n_sites = 8
    J_xy = np.random.rand()
    J_z = np.random.rand()
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    v_exact = np.zeros((2 * n_sites, 2 * n_sites, 2 * n_sites, 2 * n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0

        v_exact[j, j, i, i] = J_z / 4
        v_exact[i, i, j, j] = J_z / 4

        v_exact[j, j, i + n_sites, i + n_sites] = J_z / 4
        v_exact[i, i, j + n_sites, j + n_sites] = J_z / 4

        v_exact[j + n_sites, j + n_sites, i, i] = J_z / 4
        v_exact[i + n_sites, i + n_sites, j, j] = J_z / 4

        v_exact[j + n_sites, j + n_sites, i + n_sites, i + n_sites] = J_z / 4
        v_exact[i + n_sites, i + n_sites, j + n_sites, j + n_sites] = J_z / 4

        v_exact[j, i, j + n_sites, i + n_sites] = J_xy
        v_exact[i, j, i + n_sites, j + n_sites] = J_xy
        v_exact[j + n_sites, i + n_sites, j, i] = J_xy
        v_exact[i + n_sites, j + n_sites, i, j] = J_xy

    # converting to physics notation
    v_exact = np.transpose(v_exact, (0, 2, 1, 3))

    ham = HamHeisenberg(J_eq=J_xy,
                        J_ax=J_z,
                        mu=0,
                        connectivity=connectivity)
    v = ham.generate_two_body_integral(basis='spinorbital basis',
                                       dense=True,
                                       sym=4)

    inds = np.nonzero(v)
    for i, j, k, l in zip(*inds):
        print(i, j, k, l, v[i, j, k, l], v_exact[i, j, k, l])
    assert_allclose(v, v_exact)


def test_Ising():
    n_sites = 8
    J_xy = 0
    J_z = np.random.rand()
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    v_exact = np.zeros((n_sites, n_sites, n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0

        v_exact[j, j, i, i] = J_z / 4
        v_exact[i, i, j, j] = J_z / 4

        v_exact[j, i, j, i] = J_xy / 2
        v_exact[i, j, i, j] = J_xy / 2

    ham = HamIsing(J_ax=J_z, mu=0, connectivity=connectivity)
    v = ham.generate_two_body_integral(basis='spatial basis',
                                       dense=True,
                                       sym=4)
    # convert to chemists notation
    v = np.transpose(v, (0, 2, 1, 3))
    assert_allclose(v, v_exact)


def test_RG():
    n_sites = 8
    J_xy = np.random.rand()
    J_z = 0
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    v_exact = np.zeros((n_sites, n_sites, n_sites, n_sites))
    for i in range(n_sites):
        j = i + 1
        if j == n_sites:
            j = 0

        v_exact[j, j, i, i] = J_z / 4
        v_exact[i, i, j, j] = J_z / 4

        v_exact[j, i, j, i] = J_xy / 2
        v_exact[i, j, i, j] = J_xy / 2

    ham = HamRG(J_eq=J_xy, mu=0, connectivity=connectivity)
    v = ham.generate_two_body_integral(basis='spatial basis',
                                       dense=True,
                                       sym=4)
    # convert to chemists notation
    v = np.transpose(v, (0, 2, 1, 3))
    assert_allclose(v, v_exact)


def test_heisenberg_connectivity_mu_shape():
    r"""Test scalar mu with connectivity keeps shape (n_sites,)."""
    n_sites = 4
    connectivity = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        j = (i + 1) % n_sites
        connectivity[i, j] = 1
        connectivity[j, i] = 1

    mu_val = 0.5
    J_xy = 1.0
    J_z = 2.0

    ham = HamHeisenberg(
        mu=mu_val, J_eq=J_xy, J_ax=J_z, connectivity=connectivity
    )
    assert ham.mu.shape == (n_sites,)
    assert_allclose(ham.mu, np.full(n_sites, mu_val))
    h1_spin = ham.generate_one_body_integral(
        dense=True, basis='spinorbital basis'
    )
    assert h1_spin.shape == (2 * n_sites, 2 * n_sites)
    # In a 4-site ring, sum_{j != i} J_ax_{ij} / 2 = 2 * J_z / 2 = J_z.
    expected_diag = 0.5 * (mu_val - J_z)
    assert_allclose(np.diag(h1_spin), np.full(2 * n_sites, expected_diag))

    # Also verify HamIsing and HamRG with scalar mu and connectivity
    ham_ising = HamIsing(mu=0, J_ax=J_z, connectivity=connectivity)
    assert ham_ising.mu.shape == (n_sites,)
    h1_ising = ham_ising.generate_one_body_integral(
        dense=True, basis='spinorbital basis'
    )
    assert h1_ising.shape == (2 * n_sites, 2 * n_sites)

    ham_rg = HamRG(mu=0, J_eq=J_xy, connectivity=connectivity)
    assert ham_rg.mu.shape == (n_sites,)
    h1_rg = ham_rg.generate_one_body_integral(
        dense=True, basis='spinorbital basis'
    )
    assert h1_rg.shape == (2 * n_sites, 2 * n_sites)


def test_two_body_sym1_hermitian():
    r"""Test that sym=1 gives the same Hermitian integral as sym=2."""
    n_sites = 4
    rng = np.random.default_rng(1)
    J_eq = rng.random((n_sites, n_sites))
    J_eq = J_eq + J_eq.T
    J_ax = rng.random((n_sites, n_sites))
    J_ax = J_ax + J_ax.T
    mu = rng.random(n_sites)
    hams = [lambda: HamHeisenberg(mu=mu, J_eq=J_eq, J_ax=J_ax),
            lambda: HamIsing(mu=mu, J_ax=J_ax),
            lambda: HamRG(mu=mu, J_eq=J_eq)]
    for make_ham in hams:
        for basis in ("spinorbital basis", "spatial basis"):
            v1 = make_ham().generate_two_body_integral(
                sym=1, dense=False, basis=basis).toarray()
            v2 = make_ham().generate_two_body_integral(
                sym=2, dense=False, basis=basis).toarray()
            assert_allclose(v1, v1.T)
            assert_allclose(v1, v2)
