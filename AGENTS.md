# Developer guide

## Change-aware local validation before commits

After staging, run `uv run python scripts/check_ast_changes.py --staged` (or `python scripts/check_ast_changes.py --staged` when uv is not configured). The checker compares the staged Python files with HEAD: exit 0 means no changed Python AST; exit 1 means at least one AST changed; exit 2 means invalid source. AST equality ignores comments and formatting, but DOES NOT prove behavioral equivalence. Python docstrings are AST nodes and do count as changes.

- For documentation, comments and formatting-only changes, run applicable lint, format, and documentation checks; skip the full local test suite when runtime behavior is unaffected. Inspect docstring changes for runtime introspection or MCP descriptions and run relevant tests.
- For changed Python ASTs, run focused regression tests covering the affected behavior and newly added tests. Expand to full tests for shared interfaces, security, persistence, concurrency, dependencies, packaging, risky refactors, or impact that cannot be bounded confidently.
- For JavaScript, GUI assets, configuration, CI, and dependencies, run the relevant checks independently of Python AST equality.
- Preserve full PR/release CI, all cross-platform matrices, and any mandatory performance or integration gates. This policy changes local pre-commit test selection only. Report which checks were run and any that could not be run; never claim AST equivalence means tests passed.
