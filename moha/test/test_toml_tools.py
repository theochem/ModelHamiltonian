"""Tests for 2D lattice inputs to the TOML interface."""

import numpy as np
import pytest

toml_tools = pytest.importorskip("moha.toml_tools")


@pytest.mark.parametrize("model", ["Hubbard", "PPP"])
@pytest.mark.parametrize("bc", ["open", "periodic"])
@pytest.mark.parametrize("norb", [None, 6])
def test_2d_norb(model, bc, norb):
    """Use one orbital per site with or without an explicit count."""
    system = {"moltype": "2d", "Lx": 2, "Ly": 3, "bc": bc, "nelec": 4}
    if norb is not None:
        system["norb"] = norb
    ham = toml_tools.dict_to_ham({
        "system": system,
        "model": {"hamiltonian": model, "u_onsite": 2.0, "charge": 1.0},
    })

    assert system["norb"] == ham.n_sites == 6
    assert system["nelec"] == 4
    np.testing.assert_array_equal(ham.u_onsite, np.full(6, 2.0))
    if model == "PPP":
        np.testing.assert_array_equal(ham.charges, np.ones(6))


@pytest.mark.parametrize("model", ["Hubbard", "PPP"])
@pytest.mark.parametrize("norb", [0, 5, 7])
def test_2d_inconsistent_norb(model, norb):
    """Reject orbital counts that disagree with the lattice dimensions."""
    system = {"moltype": "2d", "Lx": 2, "Ly": 3, "norb": norb}
    data = {"system": system, "model": {"hamiltonian": model}}
    with pytest.raises(ValueError, match=rf"norb.*6.*{norb}"):
        toml_tools.dict_to_ham(data)
