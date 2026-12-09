"""Nox sessions: multi-interpreter tests plus lint/typecheck/build gates.

Local use:
    python -m pip install nox
    nox -l
    nox -s tests-3.13          # one interpreter
    nox                        # every interpreter installed on this machine

CI runs ``nox -s lint typecheck`` in the ``quality`` job and the native
``test`` matrix for full interpreter coverage. Keep both paths in sync.
"""

from __future__ import annotations

from pathlib import Path

import nox

nox.options.sessions = ["lint", "typecheck", "tests"]
nox.options.reuse_existing_virtualenvs = False

PYTHONS = ["3.10", "3.11", "3.12", "3.13"]
RUFF = "ruff==0.17.6"
MYPY = "mypy==2.4.1"
# The torch and transformers adapters are part of the shipped package, so the type check
# must see those libraries. Without them mypy silently treats the imports as missing and
# skips the very code most likely to drift.
TYPED_EXTRAS = ".[torch,transformers]"


def _sources() -> list[str]:
    """Lint the shipped package plus the tests, whichever layout is used."""
    roots = [d for d in ("src", "tests") if Path(d).is_dir()]
    return roots or ["."]


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Run the test suite on one interpreter."""
    session.install("-e", TYPED_EXTRAS)
    session.run("python", "-m", "unittest", "discover", "-s", "tests", "-q", *session.posargs)


@nox.session
def lint(session: nox.Session) -> None:
    """Ruff lint gate, identical to the pre-commit hook."""
    session.install(RUFF)
    session.run("ruff", "check", *_sources())


@nox.session
def typecheck(session: nox.Session) -> None:
    """Mypy gate over the shipped package, with the optional adapters installed."""
    session.install(MYPY)
    session.install("-e", TYPED_EXTRAS)
    session.run("mypy", "--config-file=pyproject.toml")


@nox.session
def build(session: nox.Session) -> None:
    """Build sdist and wheel."""
    session.install("build")
    session.run("python", "-m", "build")
