"""Classify Python changes before choosing regression tests.

Compare Python ASTs across a Git revision and the working tree or index.
This is a test-selection aid, not a proof of behavioral equivalence.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path


def git(*args: str) -> bytes:
    """Run Git and return its stdout."""
    return subprocess.check_output(["git", *args])


def base_python(path: str, revision: str) -> bytes | None:
    """Read the previous Python file, allowing newly created files."""
    result = subprocess.run(
        ["git", "show", f"{revision}:{path}"],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        return None
    return result.stdout


def current_python(path: str, staged: bool) -> bytes | None:
    """Read the proposed Python file from the index or working tree."""
    if staged:
        result = subprocess.run(
            ["git", "show", f":{path}"], capture_output=True, check=False
        )
        return result.stdout if result.returncode == 0 else None
    target = Path(path)
    return target.read_bytes() if target.is_file() else None


def structure(source: bytes) -> str:
    """Return a normalized AST, retaining docstrings and literal values."""
    return ast.dump(ast.parse(source), include_attributes=False)


def main() -> int:
    """Report AST-changing files and recommend whether tests are needed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Git revision to compare")
    parser.add_argument("--staged", action="store_true", help="Compare the index")
    arguments = parser.parse_args()
    args = ["diff", "--name-only", "-z", "--diff-filter=ACMRD"]
    if arguments.staged:
        args.append("--cached")
    args.append(arguments.base)
    tracked = [
        path.decode()
        for path in git(*args).split(b"\0")
        if path and path.endswith(b".py")
    ]
    if not arguments.staged:
        untracked = [
            path.decode()
            for path in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
            if path and path.endswith(b".py")
        ]
        tracked.extend(untracked)
    changed: list[str] = []
    unchanged: list[str] = []
    for path in sorted(set(tracked)):
        original = base_python(path, arguments.base)
        proposed = current_python(path, arguments.staged)
        if original is None or proposed is None:
            changed.append(path)
            continue
        try:
            if structure(original) == structure(proposed):
                unchanged.append(path)
            else:
                changed.append(path)
        except (SyntaxError, ValueError, UnicodeError) as error:
            print(f"Invalid Python in {path}: {error}", file=sys.stderr)
            return 2
    print(f"AST unchanged ({len(unchanged)}):")
    for path in unchanged:
        print(f"  {path}")
    print(f"AST changed/new ({len(changed)}):")
    for path in changed:
        print(f"  {path}")
    if changed:
        print("Run focused regression tests for changed behavior.")
        return 1
    print("No Python AST changes detected; skip tests only if other changed files are safe.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
