from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import dumbledore

ROOT = Path(__file__).resolve().parent.parent


def test_version_comes_from_the_package() -> None:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "version" in meta["project"]["dynamic"]
    assert meta["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "dumbledore.__version__"
    }
    assert re.fullmatch(r"\d+\.\d+\.\d+", dumbledore.__version__)


def test_python_dash_m_works() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "dumbledore", "version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert dumbledore.__version__ in out.stdout


def test_shell_scripts_are_declared_as_package_data() -> None:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    patterns = meta["tool"]["setuptools"]["package-data"]["dumbledore.shell"]
    shell = ROOT / "src" / "dumbledore" / "shell"
    for script in ("dumbledore.bash", "dumbledore.zsh", "dumbledore.fish"):
        assert (shell / script).is_file()
    assert {"*.bash", "*.zsh", "*.fish"} <= set(patterns)


def test_no_license_classifier_with_spdx_license() -> None:
    # Newer setuptools rejects the combination (this broke CI once).
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["license"] == "Apache-2.0"
    assert not any(c.startswith("License ::") for c in meta["project"]["classifiers"])


def test_the_dev_extra_installs_everything_the_optional_tests_need() -> None:
    """Tests that skip when a package is missing would pass silently in CI."""
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = meta["project"]["optional-dependencies"]
    dev = " ".join(extras["dev"])
    for needed in ("numpy", "starlette", "uvicorn", "cryptography", "segno"):
        assert needed in dev, f"{needed} is missing from the dev extra"
    phone = " ".join(extras["phone"])
    for needed in ("starlette", "uvicorn", "cryptography", "segno"):
        assert needed in phone


def test_optional_test_dependencies_are_importable() -> None:
    import importlib

    for name in ("numpy", "starlette", "uvicorn", "cryptography", "segno"):
        importlib.import_module(name)


def test_every_source_folder_is_a_real_package() -> None:
    # setuptools' package finder skips folders without __init__.py, so the
    # installed wheel would silently lack them.
    src = Path(__file__).resolve().parents[1] / "src" / "dumbledore"
    missing = [
        str(folder.relative_to(src))
        for folder in sorted({p.parent for p in src.rglob("*.py")})
        if "__pycache__" not in folder.parts and not (folder / "__init__.py").exists()
    ]
    assert missing == []


def test_the_model_catalog_is_declared_as_package_data() -> None:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert (
        "catalog.json"
        in meta["tool"]["setuptools"]["package-data"]["dumbledore.models"]
    )
    assert (ROOT / "src" / "dumbledore" / "models" / "catalog.json").is_file()
