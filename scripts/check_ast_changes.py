"""Plan or execute conservative local pytest selection from Git and Python ASTs.

Full CI remains the authoritative regression check. Static imports cannot
represent every runtime dependency or source-introspection effect.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


@dataclass
class Plan:
    """Describe the selected validation mode and its explanation."""

    mode: str
    reason: str
    affected: frozenset[str] = frozenset()
    groups: tuple[frozenset[str], ...] = ()


def _git(root: Path, *args: str) -> bytes:
    """Execute Git without silently treating command failures as missing files.

    Args:
        root: Repository directory.
        *args: Git arguments.

    Returns:
        Raw Git stdout.
    """
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def _paths(data: bytes) -> list[str]:
    """Decode Git's NUL-delimited paths.

    Args:
        data: Raw Git output.

    Returns:
        Repository-relative paths.
    """
    return [os.fsdecode(part) for part in data.split(b"\0") if part]


def _tree(source: bytes, path: str) -> ast.Module:
    """Parse and compile source, retaining type comments and docstrings.

    Args:
        source: Python source bytes with their original encoding.
        path: Filename used for diagnostics.

    Returns:
        Valid Python syntax tree.
    """
    tree = ast.parse(source, filename=path, type_comments=True)
    compile(tree, path, "exec", dont_inherit=True)
    return tree


def _documentation(path: str) -> bool:
    """Recognize only conventional human-facing documentation paths.

    Args:
        path: Repository-relative filename.

    Returns:
        Whether the path is eligible for the documentation-only shortcut.
    """
    name = PurePosixPath(path)
    return name.name == "AGENTS.md" or (
        name.suffix.lower() in {".md", ".rst"}
        and (name.parts[0] == "docs" or name.stem.upper() in {"README", "CHANGELOG"})
    )


def _module_names(path: str) -> set[str]:
    """Find plausible import names for repository and src-layout modules.

    Args:
        path: Repository-relative Python filename.

    Returns:
        Candidate module names, including bare names for script imports.
    """
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    names = {".".join(parts)}
    if parts and parts[0] == "src":
        names.add(".".join(parts[1:]))
    if parts:
        names.add(parts[-1])
    return names - {""}


def _prefixes(name: str) -> set[str]:
    """Include package initializers when resolving imports.

    Args:
        name: Dotted import name.

    Returns:
        All non-empty dotted prefixes.
    """
    parts = name.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)} - {""}


def _imports(tree: ast.Module, path: str) -> tuple[set[str], bool]:
    """Find static imports and flag dynamic execution/import mechanisms.

    Args:
        tree: Parsed source.
        path: File containing the source.

    Returns:
        Import names and whether unresolved dynamic dependencies are possible.
    """
    names: set[str] = set()
    dynamic = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(_prefixes(alias.name))
        elif isinstance(node, ast.ImportFrom):
            bases = {node.module or ""}
            if node.level:
                bases = set()
                for module in _module_names(path):
                    package = module.split(".")
                    if not path.endswith("/__init__.py"):
                        package.pop()
                    if len(package) >= node.level:
                        prefix = package[: len(package) - node.level + 1]
                        bases.add(".".join([*prefix, *([node.module] if node.module else [])]))
            for base in bases:
                names.update(_prefixes(base))
                for alias in node.names:
                    names.update(_prefixes(f"{base}.{alias.name}".strip(".")))
            if node.module in {"importlib", "runpy"}:
                dynamic |= any(
                    alias.name in {"import_module", "run_module", "run_path", "util", "machinery"}
                    for alias in node.names
                )
        elif isinstance(node, ast.Name) and node.id == "pytest_plugins":
            dynamic = True
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Name)
                and func.id
                in {
                    "__import__",
                    "eval",
                    "exec",
                    "import_module",
                    "run_module",
                    "run_path",
                }
            ) or (
                isinstance(func, ast.Attribute)
                and func.attr
                in {
                    "import_module",
                    "spec_from_file_location",
                    "exec_module",
                    "load_module",
                    "__import__",
                    "exec",
                    "eval",
                    "run_module",
                    "run_path",
                }
            ):
                dynamic = True
    return names, dynamic


def _impact(root: Path, changed: set[str], paths: set[str]) -> Plan:
    """Traverse reverse imports from changed files to possible test consumers.

    Args:
        root: Repository directory.
        changed: Python files with changed ASTs.
        paths: Python files in the proposed working tree.

    Returns:
        A conservative selection or a full-suite recommendation.
    """
    by_name: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        for name in _module_names(path):
            by_name[name].add(path)
    reverse: dict[str, set[str]] = defaultdict(set)
    dynamic_paths: set[str] = set()
    for path in sorted(paths):
        source = root / path
        if source.is_symlink() or not source.is_file():
            return Plan("full", f"Cannot resolve {path}")
        try:
            names, dynamic = _imports(_tree(source.read_bytes(), path), path)
        except (SyntaxError, ValueError, UnicodeError):
            return Plan("full", f"Cannot analyze {path}")
        for name in names:
            for dependency in by_name[name]:
                reverse[dependency].add(path)
        if dynamic:
            dynamic_paths.add(path)
    # Dynamic consumers may load any changed module. A shared consumer (e.g.
    # conftest) makes selection unsafe; otherwise include all its dependents.
    groups: list[frozenset[str]] = []
    for path in sorted(changed):
        closure = {path}
        pending = [path]
        while pending:
            for dependent in reverse[pending.pop()] - closure:
                closure.add(dependent)
                pending.append(dependent)
        groups.append(frozenset(closure))
    affected = set().union(*groups)
    if any(not _test_like(path) for path in changed):
        pending = list(dynamic_paths - affected)
        affected.update(pending)
        while pending:
            for dependent in reverse[pending.pop()] - affected:
                affected.add(dependent)
                pending.append(dependent)
    if any(PurePosixPath(path).name == "conftest.py" for path in affected):
        return Plan("full", "Shared pytest fixture or its dependency changed")
    return Plan(
        "select",
        "Reverse import closure; pytest will verify discovery",
        frozenset(affected),
        tuple(groups),
    )


def _test_like(path: str) -> bool:
    """Recognize conventional test filenames for conservative classification.

    Args:
        path: Repository-relative filename.

    Returns:
        Whether the name resembles a pytest test module.
    """
    name = PurePosixPath(path).name
    return name.startswith("test_") or name.endswith("_test.py")


def plan(root: Path, base: str, staged: bool) -> Plan:
    """Compare Git snapshots and choose skip, select or full validation.

    Args:
        root: Repository directory.
        base: Base commit or revision.
        staged: Whether the proposed snapshot is the Git index.

    Returns:
        Validation decision for the proposed snapshot.

    Raises:
        ValueError: If staged contents differ from the executable working tree.
    """
    revision = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()
    untracked = set(_paths(_git(root, "ls-files", "--others", "--exclude-standard", "-z")))
    if staged and (_git(root, "diff", "--name-only", "-z") or untracked):
        raise ValueError(
            "Staged validation requires no unstaged or untracked files; "
            "stage intended changes or use working-tree mode."
        )
    args = ["diff", "--raw", "-z", "--no-renames", "--no-abbrev"]
    if staged:
        args.append("--cached")
    records = _git(root, *args, revision).split(b"\0")
    changes: dict[str, tuple[str, str, str]] = {}
    for i in range(0, len(records) - 1, 2):
        old_mode, new_mode, _, _, status = records[i].decode("ascii").lstrip(":").split()
        changes[os.fsdecode(records[i + 1])] = (old_mode, new_mode, status)
    if not staged:
        for path in untracked:
            changes[path] = ("000000", "100644", "A")
    changed: set[str] = set()
    full_reason = ""
    for path, (old_mode, new_mode, status) in sorted(changes.items()):
        target = root / path
        if path.endswith(".py") and status != "D" and not target.is_symlink() and target.is_file():
            proposed = _git(root, "show", f":{path}") if staged else target.read_bytes()
            new_tree = _tree(proposed, path)
        else:
            new_tree = None
        if old_mode != new_mode or status != "M" or new_mode not in {"100644", "100755"}:
            if not (_documentation(path) and status in {"A", "D"} and not target.is_symlink()):
                full_reason = f"Added, removed, renamed or mode-changed file: {path}"
            continue
        if not path.endswith(".py"):
            if not _documentation(path):
                full_reason = f"Non-Python runtime/configuration change: {path}"
            continue
        if new_tree is None:
            full_reason = f"Cannot read proposed Python file: {path}"
            continue
        old_tree = _tree(_git(root, "show", f"{revision}:{path}"), path)
        if ast.dump(old_tree) != ast.dump(new_tree):
            changed.add(path)
    if full_reason:
        return Plan("full", full_reason)
    if not changed:
        return Plan("skip", "No Python AST or non-documentation changes")
    if any(
        PurePosixPath(path).name in {"conftest.py", "__init__.py", "setup.py"}
        or path.startswith("scripts/")
        for path in changed
    ):
        return Plan("full", "Shared package, fixture, setup or tooling changed")
    paths = set(_paths(_git(root, "ls-files", "-z"))) | untracked
    return _impact(root, changed, {path for path in paths if path.endswith(".py")})


class _Selection:
    """Select collected pytest items by their actual source files."""

    def __init__(self, root: Path, decision: Plan) -> None:
        """Store the selection inputs.

        Args:
            root: Repository directory.
            decision: Impact analysis result.
        """
        self.root = root
        self.affected = decision.affected
        self.groups = decision.groups

    def pytest_configure(self, config: pytest.Config) -> None:
        """Reject distributed execution because workers cannot use this local plugin.

        Args:
            config: Pytest configuration.

        Raises:
            pytest.UsageError: If xdist workers are enabled during selection.
        """
        if config.getoption("numprocesses", default=0):
            import pytest

            raise pytest.UsageError("AST impact selection requires --serial with pytest-xdist.")

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        """Filter real collected items; leave everything if nothing matches.

        Args:
            config: Pytest configuration and plugin manager.
            items: Actual collected test items, modified in place.
        """
        files: dict[str, list[pytest.Item]] = defaultdict(list)
        for item in items:
            try:
                path = item.path.relative_to(self.root).as_posix()
            except ValueError:
                print("AST impact: test outside repository; running full suite.", flush=True)
                return
            files[path].append(item)
        if not self.groups or any(not group.intersection(files) for group in self.groups):
            print("AST impact: unmapped change; running full suite.", flush=True)
            return
        selected = [
            item
            for item in items
            if item.path.relative_to(self.root).as_posix() in self.affected
            or item.path.relative_to(self.root).as_posix() == "tests/test_docstrings.py"
        ]
        selected_ids = {id(item) for item in selected}
        deselected = [item for item in items if id(item) not in selected_ids]
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
        print(
            f"AST impact: selected {len(selected)} of {len(selected) + len(deselected)} tests.",
            flush=True,
        )


def _run(root: Path, decision: Plan, serial: bool) -> int:
    """Execute pytest with the project's interpreter and collection settings.

    Args:
        root: Repository directory.
        decision: Impact analysis result.
        serial: Disable configured pytest-xdist workers for in-process selection.

    Returns:
        Pytest exit code, or zero when no run is needed.
    """
    if decision.mode == "skip":
        return 0
    import pytest

    os.chdir(root)
    sys.path.insert(0, str(root))
    if decision.mode == "full":
        return int(pytest.main(["-q"]))
    # The plugin is local to this process, so distributed collection is unsafe.
    pytest.hookimpl(trylast=True)(_Selection.pytest_collection_modifyitems)
    args = ["-q", "-n", "0"] if serial else ["-q"]
    return int(pytest.main(args, plugins=[_Selection(root, decision)]))


def main() -> int:
    """Report a validation decision or execute it with --run.

    Returns:
        Zero for a skip/success, one for a plan requiring tests, two for an
        invalid snapshot, or the actual pytest exit code with --run.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--run", action="store_true", help="Execute selected or full pytest")
    parser.add_argument("--serial", action="store_true", help="Disable xdist for selection")
    args = parser.parse_args()
    try:
        root = Path(os.fsdecode(_git(Path.cwd(), "rev-parse", "--show-toplevel").rstrip(b"\n")))
        decision = plan(root, args.base, args.staged)
    except (
        OSError,
        subprocess.CalledProcessError,
        SyntaxError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"AST impact: cannot validate snapshot: {error}", file=sys.stderr)
        return 2
    print(f"AST impact: {decision.mode.upper()} — {decision.reason}", flush=True)
    if args.run:
        return _run(root, decision, args.serial)
    for path in sorted(decision.affected):
        print(f"  {path}")
    return int(decision.mode != "skip")


if __name__ == "__main__":
    sys.exit(main())
