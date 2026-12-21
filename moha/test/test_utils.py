import numpy as np
from numpy.testing import assert_allclose
import pytest

from moha.utils import convert_indices, fill_o2


def test_convert_indices_numpy_integers():
    """Test convert_indices with np.int64 and np.int32 inputs."""
    p, q = convert_indices(
        4, np.int64(1), np.int64(2), np.int32(3), np.int64(0)
    )
    assert [p, q] == [6, 12]
    assert convert_indices(4, np.int64(p), np.int64(q)) == [1, 2, 3, 0]


def test_fill_o2_antisymmetry():
    """Test fill_o2 populates antisymmetric entries."""
    o2 = np.zeros((3, 3, 3, 3))
    o2[0, 1, 0, 2] = 2.5
    o2[1, 2, 0, 1] = -1.25

    filled = fill_o2(o2.copy())
    assert_allclose(filled[0, 1, 0, 2], 2.5)
    assert_allclose(filled[1, 0, 0, 2], -2.5)
    assert_allclose(filled[0, 1, 2, 0], -2.5)
    assert_allclose(filled[1, 0, 2, 0], 2.5)

    assert_allclose(filled[1, 2, 0, 1], -1.25)
    assert_allclose(filled[2, 1, 0, 1], 1.25)
    assert_allclose(filled[1, 2, 1, 0], 1.25)
    assert_allclose(filled[2, 1, 1, 0], -1.25)


def test_fill_o2_rejects_equal_indices():
    """Test fill_o2 raises ValueError before mutating when i == j or k == l."""
    o2_bra = np.zeros((3, 3, 3, 3))
    o2_bra[0, 1, 0, 2] = 2.5
    o2_bra[1, 1, 0, 2] = 1.0
    o2_bra_orig = o2_bra.copy()
    with pytest.raises(ValueError):
        fill_o2(o2_bra)
    assert_allclose(o2_bra, o2_bra_orig)

    o2_ket = np.zeros((3, 3, 3, 3))
    o2_ket[0, 1, 0, 2] = 2.5
    o2_ket[0, 1, 2, 2] = 1.0
    o2_ket_orig = o2_ket.copy()
    with pytest.raises(ValueError):
        fill_o2(o2_ket)
    assert_allclose(o2_ket, o2_ket_orig)
