import warnings

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import SparseEfficiencyWarning, csr_matrix, lil_matrix

from moha import HamHub
from moha.api import expand_sym


def test_to_dense_returns_ndarray():
    """Test to_dense returns np.ndarray (not np.matrix) for sparse inputs."""
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])
    ham = HamHub(adj, alpha=-0.3, beta=-1.0, u_onsite=np.ones(2))
    h = ham.generate_one_body_integral(basis="spinorbital basis", dense=True)
    assert type(h) is np.ndarray
    assert not isinstance(h, np.matrix)
    assert h[0].shape == (4,)

    lil = lil_matrix(np.eye(3))
    csr = csr_matrix(np.eye(3))
    assert type(ham.to_dense(lil, dim=2)) is np.ndarray
    assert type(ham.to_dense(csr, dim=2)) is np.ndarray


def test_expand_sym_csr_no_efficiency_warning():
    """Test expand_sym handles csr_matrix without SparseEfficiencyWarning."""
    v = lil_matrix((4, 4))
    v[0, 1] = 2.0
    v_csr = v.tocsr()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SparseEfficiencyWarning)
        out = expand_sym(4, v_csr, nbody=2)

    assert not any(
        issubclass(w.category, SparseEfficiencyWarning) for w in caught
    )
    arr = out.toarray()
    assert_allclose(arr[0, 1], 2.0)
    assert_allclose(arr[1, 0], 2.0)
    assert_allclose(arr[0, 2], 2.0)
    assert_allclose(arr[2, 0], 2.0)
