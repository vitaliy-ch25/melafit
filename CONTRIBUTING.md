# Contributing to melafit

Thank you for your interest in melafit. Bug reports, questions,
suggestions and code contributions are welcome.

## Reporting bugs and requesting features

Please open an [issue](https://github.com/vitaliy-ch25/melafit/issues).
For bugs, include the melafit and Python versions, your operating system,
a minimal code example, the full error message and, if possible, a small
anonymized data file. For larger changes, please open an issue to discuss
them before starting work.

## Development setup

Follow the developer installation in the [README](README.md): clone the
repository and create the environment with
`conda env create -f melafit-dev.yml`.

## Running the tests

Run the tests from the repository root:

    python -m pytest tests

Tests run automatically on GitHub for Linux, Windows and macOS with
Python 3.12 to 3.14.

## Submitting changes

- Add tests for new functionality (unittest style, in `tests/`).
- Use NumPy-style docstrings consistent with the existing code.
- Open pull requests against the `dev` branch.

## Contact

For inquiries that should not be public, write to
melafit.project@gmail.com.