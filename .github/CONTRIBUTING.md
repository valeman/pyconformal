# Contributing to pyconformal

Contributions are welcome: new methods, bug reports, benchmarks, documentation.

## Where things go

- **A method you want added:** open a [method request](https://github.com/valeman/pyconformal/issues/new?template=method_request.yml). Vote on existing requests with a thumbs-up on the issue; the most-wanted come first.
- **A bug:** open a [bug report](https://github.com/valeman/pyconformal/issues/new?template=bug_report.yml) with a short script that reproduces it.
- **An idea or a question:** start a [discussion](https://github.com/valeman/pyconformal/discussions).
- **Something to work on:** issues labelled `good first issue` and `help wanted` are open to anyone. Comment on the issue before you start so two people do not do the same work.

## How changes reach main

`main` is protected: every change, the maintainer's included, goes through a pull request from a branch, and is
merged only when the `tests` and `docs` checks pass (the docs check builds the site with `--strict`). Nobody pushes to
`main` directly.

The documentation site documents the release on PyPI. It is deployed when a GitHub release is published (from that
release's tag), not on every merge, so pages for unreleased code never reach users of the current release.

Commit messages carry no AI co-author or session-link trailers. The hook in `.githooks/` strips them; turn it on once
per clone with `git config core.hooksPath .githooks`.

## What a new method needs

Every method in the package meets the same three rules. A pull request for a new method is merged when it does too.

1. **Exact.** Thresholds come from `conformal_quantile` (or the same order statistic, written out). Do not compute a
   quantile rank any other way in a method that claims a finite-sample guarantee. Where a reference implementation
   departs from the method as published (a study's or an author's code), the default follows the method as published
   and the departure is available only behind an explicit option (`study=True` or similar), documented as such.
2. **Proved.** Tests check the method three ways:
   - against a short reference written straight from the paper;
   - against existing code, where there is any, on the same inputs;
   - against the guarantee itself, on small calibration sets.
3. **Fast.** Written for the speed the algorithm allows. Compiled code runs with numba when it is installed; without
   numba the same code runs as plain Python or NumPy and gives the same answer, more slowly. Include a benchmark script
   in `project/benchmarks/` if you claim a speed-up.

It also follows the one interface: `fit`, `calibrate`, `predict_*`, and `update` or `run` for online methods; `alpha`
for the level; the estimator is optional; `get_params`/`set_params` for every estimator.

pyconformal writes its own point models, quantile regressions and decompositions (no scikit-learn or statsmodels in
the defaults). Each one validates its inputs (NaN, infinite values, empty data, wrong number of columns) and is tested
for that as well as for its answers.

## Licences

Do not copy code from a project whose licence does not allow it (GPL, LGPL, or no licence at all). Write from the
paper and compare outputs by running the other code. Methods that follow other people's released code are listed,
with their licences, in `THIRD_PARTY_NOTICES.md`.

## Setup

```
git clone https://github.com/valeman/pyconformal
cd pyconformal
git config core.hooksPath .githooks
pip install -e ".[test,fast]"
pytest
```

All tests must pass with and without numba. Tests of the compiled paths, and those that compare against optional
packages, skip when those are not installed.
