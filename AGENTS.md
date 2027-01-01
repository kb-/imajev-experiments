# Developer guide

## Change-aware local validation before commits

After staging intended changes, run:

```bash
uv run python scripts/check_ast_changes.py --staged --run
```

The runner compares HEAD with the index (or working tree without `--staged`),
validates Python syntax, and compares ASTs including docstrings and type comments.
It skips pytest only when the ASTs are unchanged and any other changes are
conventional documentation. Added, deleted, renamed, mode-changed or unknown
runtime/configuration files require the full Python suite. Mixed staged and
unstaged/untracked work is rejected in staged mode so tests exercise the snapshot
being committed. Use `--base REV` to compare another revision, or omit `--run`
for a plan (exit 0 = skip, 1 = tests required, 2 = invalid snapshot).

For changed Python ASTs, the runner traverses reverse static imports (including
relative imports and src layouts), includes identifiable dynamic import consumers,
and selects actual pytest-collected test items by their paths. It runs the full
suite if any change cannot be mapped to a collected test, a shared fixture is
affected, or source analysis is uncertain. Collection and test failures propagate.

This is a local optimization, not a proof of behavioral equivalence or complete
runtime dependency coverage. Source introspection, line-sensitive behavior,
dynamic loading, ignored data/configuration, external processes, and shared
state can escape static analysis. Run the full suite explicitly when behavior
is risky or impact is uncertain (including shared interfaces, security,
persistence, concurrency, dependencies, packaging, and significant refactors).
Always run applicable lint, formatting, type and documentation checks even when
pytest is skipped. Non-Python tests, JavaScript, GUI assets, integration and
performance gates are independent; preserve all existing CI and release checks.

Report actual commands, test counts and checks that could not be run. No Git
hook, CI gate or automatic merge is installed by this policy.
