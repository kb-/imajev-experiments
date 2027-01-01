"""Exercise the impact runner with real Git snapshots and pytest collection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_ast_changes.py"


def _git(root: Path, *args: str) -> None:
    """Execute a Git fixture command.

    Args:
        root: Temporary repository.
        *args: Git command arguments.
    """
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _write(root: Path, path: str, source: str) -> None:
    """Create or replace a fixture file.

    Args:
        root: Temporary repository.
        path: Relative filename.
        source: New file contents.
    """
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a clean repository with isolated and transitive test consumers.

    Args:
        tmp_path: Pytest's temporary directory.

    Returns:
        Initialized and committed repository.
    """
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _write(tmp_path, ".gitignore", "__pycache__/\n.pytest_cache/\n")
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/value.py", "value = 1\n")
    _write(tmp_path, "pkg/wrapper.py", "from .value import value\n")
    _write(tmp_path, "pkg/other.py", "other = 3\n")
    _write(tmp_path, "pkg/unused.py", "unused = 4\n")
    _write(
        tmp_path,
        "tests/test_value.py",
        "from pkg.wrapper import value\ndef test_value():\n    assert value > 0\n",
    )
    _write(
        tmp_path,
        "tests/test_other.py",
        "from pkg.other import other\ndef test_other():\n    assert other == 3\n",
    )
    _write(tmp_path, "README.md", "# Example\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "baseline")
    return tmp_path


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Invoke the real command in a fresh interpreter.

    Args:
        repo: Temporary repository.
        *args: Selector command arguments.

    Returns:
        Process result including stdout and stderr.
    """
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_transitive_selection(repo: Path) -> None:
    """Run only tests importing the changed module, even through relative imports.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "pkg/value.py", "value = 2\n")
    result = _run(repo, "--run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "selected 1 of 2 tests" in result.stdout
    assert "1 passed" in result.stdout


def test_selected_failure_propagates(repo: Path) -> None:
    """Return a real failure instead of treating selection as a test pass.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "pkg/value.py", "value = -1\n")
    result = _run(repo, "--run")
    assert result.returncode == 1
    assert "1 failed" in result.stdout


def test_comment_and_documentation_skip(repo: Path) -> None:
    """Skip execution for unchanged AST plus conventional documentation.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "pkg/value.py", "# comment\nvalue   =   1\n")
    _write(repo, "README.md", "# Updated\n")
    result = _run(repo, "--run")
    assert result.returncode == 0
    assert "SKIP" in result.stdout


@pytest.mark.parametrize(
    "source", ["value = 1  # type: int\n", '"""Runtime documentation."""\nvalue = 1\n']
)
def test_semantic_metadata(repo: Path, source: str) -> None:
    """Retain type comments and runtime docstrings in the AST.

    Args:
        repo: Temporary repository.
        source: Proposed source containing semantic metadata.
    """
    _write(repo, "pkg/value.py", source)
    result = _run(repo)
    assert result.returncode == 1
    assert "SELECT" in result.stdout


@pytest.mark.parametrize("source", ["def broken(:\n", "return 1\n"])
def test_invalid_new_file(repo: Path, source: str) -> None:
    """Reject new files that cannot be parsed or compiled.

    Args:
        repo: Temporary repository.
        source: Invalid Python code.
    """
    _write(repo, "broken.py", source)
    assert _run(repo, "--run").returncode == 2


def test_non_python_and_rename(repo: Path) -> None:
    """Require full validation for configuration changes and cross-type renames.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "settings.json", "{}")
    assert "FULL" in _run(repo).stdout
    (repo / "settings.json").unlink()
    _git(repo, "mv", "pkg/value.py", "pkg/value.txt")
    assert "FULL" in _run(repo, "--staged").stdout


def test_unmapped_change_runs_full(repo: Path) -> None:
    """Run all tests if even one changed source file has no discovered consumer.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "pkg/unused.py", "unused = 5\n")
    _write(repo, "pkg/value.py", "value = 2\n")
    result = _run(repo, "--run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "unmapped change" in result.stdout
    assert "2 passed" in result.stdout


def test_staged_snapshot(repo: Path) -> None:
    """Reject mixed index/worktree state and accept a clean staged snapshot.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "pkg/value.py", "value = 2\n")
    _git(repo, "add", "pkg/value.py")
    assert "SELECT" in _run(repo, "--staged").stdout
    _write(repo, "pkg/value.py", "value = 3\n")
    assert _run(repo, "--staged", "--run").returncode == 2


def test_shared_fixture(repo: Path) -> None:
    """Escalate shared fixture dependencies to full validation.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "tests/conftest.py", "from pkg.value import value\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fixture")
    _write(repo, "pkg/value.py", "value = 3\n")
    assert "FULL" in _run(repo).stdout


def test_invalid_base(repo: Path) -> None:
    """Fail closed when Git cannot resolve the requested base.

    Args:
        repo: Temporary repository.
    """
    assert _run(repo, "--base", "missing-ref").returncode == 2


def test_dynamic_consumer(repo: Path) -> None:
    """Include tests which may load changed modules through dynamic imports.

    Args:
        repo: Temporary repository.
    """
    _write(
        repo,
        "tests/test_dynamic.py",
        "import importlib\ndef test_dynamic():\n    assert importlib.import_module('pkg.value').value > 0\n",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "dynamic consumer")
    _write(repo, "pkg/value.py", "value = 2\n")
    result = _run(repo, "--run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "selected 2 of 3 tests" in result.stdout


def test_config_change_runs_full(repo: Path) -> None:
    """Execute the full suite when the changed file is runtime configuration.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "settings.json", "{}")
    result = _run(repo, "--run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FULL" in result.stdout
    assert "2 passed" in result.stdout


def test_collection_failure(repo: Path) -> None:
    """Propagate collection errors rather than interpreting them as no tests.

    Args:
        repo: Temporary repository.
    """
    _write(repo, "tests/test_other.py", "import nonexistent_impact_fixture_module\n")
    _write(repo, "pkg/value.py", "value = 2\n")
    result = _run(repo, "--run")
    assert result.returncode != 0
    assert "ERROR" in result.stdout


def test_empty_collection(repo: Path) -> None:
    """Propagate pytest's no-tests-collected status.

    Args:
        repo: Temporary repository.
    """
    (repo / "tests/test_other.py").unlink()
    (repo / "tests/test_value.py").unlink()
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "empty suite")
    _write(repo, "pkg/value.py", "value = 2\n")
    assert _run(repo, "--run").returncode == 5
