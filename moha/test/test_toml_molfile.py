"""Tests for reading molfiles in the TOML interface."""

import numpy as np
import pytest

pytest.importorskip("toml")

from moha.toml_tools.tools import build_connectivity_molfile  # noqa: E402


def write_chain(path, natoms):
    """Write a V2000 molfile of a carbon chain with symbolic bonds."""
    lines = ["chain", "", ""]
    lines.append(f"{natoms:3d}{natoms - 1:3d}"
                 "  0  0  0  0  0  0  0  0999 V2000")
    for i in range(natoms):
        lines.append(f"{1.4 * i:10.4f}{0.0:10.4f}{0.0:10.4f} C   0  0  0  0")
    for i in range(1, natoms):
        lines.append(f"{i:3d}{i + 1:3d}  0  0  0  0")
    lines.append("M  END")
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("natoms", [10, 100])
def test_molfile_fixed_width_fields(tmp_path, natoms):
    """Read the counts and bond lines once indices reach 100."""
    mol_file = tmp_path / "chain.mol"
    write_chain(mol_file, natoms)
    data = {"system": {"molfile": str(mol_file)}}

    adjacency = build_connectivity_molfile(data)

    assert data["system"]["norb"] == natoms
    assert data["system"]["nelec"] == natoms
    expected = np.eye(natoms, k=1) + np.eye(natoms, k=-1)
    np.testing.assert_array_equal(adjacency, expected)
