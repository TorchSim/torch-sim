## Summary

* Feature 1
* Fix 1

## Checklist

Before a pull request can be merged, the following items must be checked:

* [ ] Doc strings have been added in the [Google docstring format](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html#example-google).
* [ ] Run `prek run --all-files` (pinned ruff with preview rules, ty, typos) on your code.
* [ ] Tests have been added or updated for any new functionality or bug fixes.
* [ ] If you used a coding agent, either a separate agent reviewed the diff or the summary notes that the review was skipped.

<!-- We highly recommended installing the `prek` hooks running in CI locally to speedup the development process. Simply run `uv sync && uv run prek install` to install the hooks which will check your code before each commit. -->
