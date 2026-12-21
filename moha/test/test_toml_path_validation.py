"""Tests for path validation in toml_tools and confirmation in gpt."""

import json
import sys
from types import SimpleNamespace
import pytest

try:
    import toml  # noqa: F401
except ModuleNotFoundError:
    try:
        import tomllib
    except ModuleNotFoundError:
        pytest.skip("toml/tomllib not installed", allow_module_level=True)
    else:
        def _load_toml(path):
            with open(path, "rb") as f:
                return tomllib.load(f)

        sys.modules["toml"] = SimpleNamespace(load=_load_toml)

from moha.toml_tools.tools import (  # noqa: E402
    build_connectivity_molfile,
    dict_to_ham,
)


def _base_1d_config(outdir=".", prefix="model", save_integrals=True,
                    integral_format="fcidump"):
    """Build a minimal 1D Hubbard config dictionary for testing."""
    return {
        "control": {
            "outdir": outdir,
            "save_integrals": save_integrals,
            "integral_format": integral_format,
            "prefix": prefix,
        },
        "system": {
            "moltype": "1d",
            "bc": "open",
            "norb": 2,
            "nelec": 2,
            "symmetry": 1,
        },
        "model": {
            "hamiltonian": "hubbard",
            "alpha": 0.0,
            "beta": -1.0,
            "u_onsite": 1.0,
        },
    }


@pytest.mark.parametrize(
    "bad_outdir", ["../escape", "../../etc", "sub/../../x"]
)
def test_dict_to_ham_rejects_outdir_traversal(tmp_path, bad_outdir):
    """Ensure outdir cannot escape base_dir via path traversal."""
    cfg = _base_1d_config(outdir=bad_outdir)
    with pytest.raises(ValueError, match="escapes allowed base directory"):
        dict_to_ham(cfg, base_dir=tmp_path)


def test_dict_to_ham_rejects_absolute_outdir_outside_base(tmp_path):
    """Ensure an absolute outdir outside base_dir is rejected."""
    outside = tmp_path.parent / "outside_dir"
    cfg = _base_1d_config(outdir=str(outside))
    with pytest.raises(ValueError, match="escapes allowed base directory"):
        dict_to_ham(cfg, base_dir=tmp_path)


@pytest.mark.parametrize(
    "bad_prefix",
    ["../evil", "nested/evil", "nested\\evil", ".", "..", ""],
)
def test_dict_to_ham_rejects_invalid_prefix(tmp_path, bad_prefix):
    """Ensure prefix cannot contain path separators or traversal."""
    cfg = _base_1d_config(outdir="out", prefix=bad_prefix)
    with pytest.raises(ValueError):
        dict_to_ham(cfg, base_dir=tmp_path)


def test_dict_to_ham_allows_safe_subdir_and_prefix(tmp_path):
    """Ensure valid relative outdir and prefix inside base_dir succeed."""
    cfg = _base_1d_config(outdir="outputs", prefix="h2_test")
    dict_to_ham(cfg, base_dir=tmp_path)
    expected = tmp_path / "outputs" / "h2_test.fcidump"
    assert expected.is_file()


def test_molfile_rejects_traversal_outside_base(tmp_path):
    """Ensure molfile cannot escape base_dir."""
    outside_mol = tmp_path.parent / "outside.mol"
    outside_mol.write_text("dummy\n")
    data = {
        "system": {
            "moltype": "molfile",
            "molfile": f"../{outside_mol.name}",
        }
    }
    try:
        with pytest.raises(ValueError, match="escapes allowed base directory"):
            build_connectivity_molfile(data, base_dir=tmp_path)
    finally:
        if outside_mol.exists():
            outside_mol.unlink()


def test_generate_ham_requires_confirmation_to_save(tmp_path, monkeypatch):
    """Ensure LLM-requested file writes require confirmation."""
    pytest.importorskip("openai")
    pytest.importorskip("tenacity")
    from moha.gpt import gpt

    tool_args = json.dumps({
        "hamiltonian": "Hubbard",
        "moltype": "1d",
        "bc": "open",
        "norb": 2,
        "nelec": 2,
        "alpha": 0.0,
        "beta": -1.0,
        "u_onsite": 1.0,
        "save_integrals": "true",
        "integral_format": "fcidump",
        "outdir": "llm_out",
        "prefix": "llm_test",
        "explanation": "2-site Hubbard model.",
    })
    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    to_dict=lambda: {
                        "tool_calls": [
                            {"function": {"arguments": tool_args}}
                        ]
                    }
                )
            )
        ]
    )

    monkeypatch.setattr(gpt, "load_config", lambda: ("fake-key", "gpt-test"))
    monkeypatch.setattr(gpt, "OpenAI", lambda api_key: object())
    monkeypatch.setattr(
        gpt, "chat_completion_request", lambda **kwargs: fake_resp
    )

    # Declining confirmation must skip writing files
    monkeypatch.setattr("builtins.input", lambda _: "n")
    gpt.generate_ham("2-site Hubbard", base_dir=tmp_path)
    assert not (tmp_path / "llm_out" / "llm_test.fcidump").exists()

    # Confirming must write inside base_dir
    monkeypatch.setattr("builtins.input", lambda _: "y")
    gpt.generate_ham("2-site Hubbard", base_dir=tmp_path)
    assert (tmp_path / "llm_out" / "llm_test.fcidump").is_file()
