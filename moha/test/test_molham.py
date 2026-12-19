"""Testing the MolHam class."""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
from moha.molkit import utils
from moha.molkit.hamiltonians import MolHam


def test_antisymmetrize():
    """Test antisymmetrization of two-electron integrals."""
    one_body = np.eye(2)
    two_body = np.zeros((2, 2, 2, 2))
    two_body[0, 0, 1, 1] = 1.0
    two_body[1, 1, 0, 0] = 1.0

    mol_ham = MolHam(one_body=one_body, two_body=two_body)
    mol_ham.spinize_H()
    mol_ham.antisymmetrize()

    expected_two_body_aa = np.zeros((2, 2, 2, 2))
    expected_two_body_aa[0, 0, 1, 1] = 1
    expected_two_body_aa[1, 1, 0, 0] = 1
    expected_two_body_aa[0, 1, 0, 1] = 0
    expected_two_body_aa[1, 0, 1, 0] = 0

    assert_allclose(mol_ham.two_body[:2, :2, :2, :2], expected_two_body_aa)


def test_to_geminal():
    """Test conversion to geminal basis."""
    n_orb = 4
    two_body = np.zeros((2, 2, 2, 2))
    two_body[0, 0, 1, 1] = 1.0
    two_body[1, 1, 0, 0] = 1.0
    two_body[1, 0, 0, 1] = 1.0
    two_body[0, 1, 1, 0] = 1.0

    geminal_true = np.array([
        [-2.0]
    ])
    geminal = utils.tools.to_geminal(two_body, type='h2')
    assert_equal(geminal.shape, (1, 1))
    assert_allclose(geminal, geminal_true)


def test_to_reduced_ham():
    """Test conversion to reduced Hamiltonian."""
    n_orb = 2
    one_body = np.eye(n_orb)
    two_body = np.zeros((n_orb, n_orb, n_orb, n_orb))
    two_body[0, 0, 1, 1] = 1.0
    two_body[1, 1, 0, 0] = 1.0

    mol_ham = MolHam(one_body=one_body, two_body=two_body)
    reduced_ham = mol_ham.to_reduced(n_elec=2)

    # sum over the spin-orbital indices
    reduced_ham = reduced_ham[:2, :2, :2, :2] +\
        reduced_ham[2:, 2:, 2:, 2:] +\
        reduced_ham[:2, 2:, :2, 2:] +\
        reduced_ham[2:, :2, 2:, :2]
    reduced_ham *= 0.25

    reduced_ham_true = 0.5 * two_body
    reduced_ham_true[0, 0, 0, 0] = 1
    reduced_ham_true[1, 1, 1, 1] = 1
    reduced_ham_true[0, 1, 0, 1] = 1
    reduced_ham_true[1, 0, 1, 0] = 1

    assert_allclose(reduced_ham, reduced_ham_true)


def test_antisymmetrize_two_body_inplace():
    """Test antisymmetrize_two_body respects inplace=True and inplace=False."""
    from moha.molkit.utils.spinops import antisymmetrize_two_body

    rng = np.random.default_rng(0)
    orig = rng.normal(size=(4, 4, 4, 4))
    expected = orig - np.einsum("pqrs->pqsr", orig)

    copy_in = orig.copy()
    out_false = antisymmetrize_two_body(copy_in, inplace=False)
    assert_allclose(copy_in, orig)
    assert_allclose(out_false, expected)

    in_arr = orig.copy()
    out_true = antisymmetrize_two_body(in_arr, inplace=True)
    assert out_true is in_arr
    assert_allclose(in_arr, expected)


def test_from_fcidump_closes_file(tmp_path):
    """Test MolHam.from_fcidump loads integrals and closes the file."""
    fcidump = tmp_path / "test.fcidump"
    fcidump.write_text(
        " &FCI NORB=2,NELEC=2,MS2=0,\n"
        "  ORBSYM=1,1,\n"
        "  ISYM=1,\n"
        " &END\n"
        "  0.5  1  1  1  1\n"
        " -1.0  1  1  0  0\n"
        "  0.2  0  0  0  0\n"
    )
    mol_ham = MolHam()
    mol_ham.from_fcidump(str(fcidump))
    assert_allclose(mol_ham.zero_body, 0.2)
    assert_allclose(mol_ham.one_body[0, 0], -1.0)
    assert_allclose(mol_ham.two_body[0, 0, 0, 0], 0.5)
    # File should be closed so unlinking succeeds on Windows
    fcidump.unlink()
