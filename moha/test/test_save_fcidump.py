"""Tests for saving a Hamiltonian in the FCIDUMP format."""

import io

import numpy as np
import pytest

from moha import HamHub


def _hubbard(sym):
    ham = HamHub(np.array([[0, 1.0], [1.0, 0]]), alpha=0, beta=-1,
                 u_onsite=np.array([2.0, 2.0]), sym=sym)
    ham.generate_zero_body_integral()
    ham.generate_one_body_integral(basis="spatial basis", dense=True)
    ham.generate_two_body_integral(basis="spatial basis", dense=False, sym=sym)
    return ham


def _one_body_lines(text):
    lines = [line.split() for line in text.splitlines()[4:]]
    return {(int(i), int(j)): float(v)
            for v, i, j, k, l in lines if (k, l) == ("0", "0") and i != "0"}


@pytest.mark.parametrize("sym", [1, 2, 4, 8])
def test_save_fcidump_one_body(sym):
    """The hopping term is written once, whatever the symmetry is."""
    buf = io.StringIO()
    _hubbard(sym).save_fcidump(buf, nelec=2)
    assert _one_body_lines(buf.getvalue()) == {(2, 1): -1.0}


def test_save_fcidump_file_name(tmp_path):
    """A file name works, and the file is complete after the call."""
    path = tmp_path / "hub.fcidump"
    _hubbard(8).save_fcidump(str(path), nelec=2)
    text = path.read_text()
    assert "&END" in text
    assert _one_body_lines(text) == {(2, 1): -1.0}
