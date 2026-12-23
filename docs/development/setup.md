---
title: Setup & Workflow
---

# Setup & Workflow

## Contributing

Report bugs and suggest features on the
[issue tracker](https://github.com/OpenSourceEconomics/pylcm/issues). If you are an
external contributor, describe your proposed change there and wait for a maintainer's
invitation before starting work. The
[contribution guide](https://github.com/OpenSourceEconomics/pylcm/blob/main/CONTRIBUTING.md)
explains how to share a change from a fork and how to disclose AI assistance.

## Setup

pylcm uses [pixi](https://pixi.sh/) for dependency management. Python 3.15+ is required.

```bash
# Clone the repository
git clone https://github.com/OpenSourceEconomics/pylcm.git
cd pylcm
```

The first `pixi run` command will install dependencies automatically, but you can run
`pixi install` explicitly if you prefer. Run `pixi task list` to see all available
tasks.

Install pre-commit hooks (requires [prek](https://github.com/j178/prek)):

```bash
pixi global install prek
prek install
```

## Running Tests

```bash
# All tests
pixi run tests

# Tests with coverage
pixi run tests-with-cov

# Specific test file
pixi run pytest tests/test_specific_module.py

# Specific test function
pixi run pytest tests/test_specific_module.py::test_function_name
```

## Code Quality

```bash
# Type checking (ty, not mypy; a pre-commit hook that resolves third-party
# imports from the pixi env named in `[tool.ty] environment.python`)
prek run ty --all-files

# Run all pre-commit hooks (includes the ty hook)
prek run --all-files
```

## Building Documentation

```bash
# Build docs
pixi run build-docs

# Live preview (watches for changes)
pixi run view-docs
```
