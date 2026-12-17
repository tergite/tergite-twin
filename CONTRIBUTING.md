# Contributing to tergite-twin

**This project is currently not accepting pull requests from the general public yet.**

**It is currently being developed by the core developers only.**

[Chalmers Next Labs AB (CNL)](https://chalmersnextlabs.se) manages and maintains this project on behalf of all
contributors.

## General information about contributions

Tergite is developed on a separate version control system and mirrored on GitHub.
If you are reading this on GitHub, then you are looking at a mirror.

The following subsections are only relevant for people that are onboarded on the internal version control system.

### Contribute by using merge requests

Merge requests are the best way to propose changes to the codebase. We use a pattern similar to the
[GitHub Flow](https://docs.github.com/en/get-started/quickstart/github-flow) and actively welcome your merge
requests.

1. Clone the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation. If you've finished something on the
   [roadmap](./ROADMAP.md), take it off.
4. Ensure the test suite passes. Run: `uv run pytest tergite_twin -n 4`
5. Make sure your code lints. Run: `uv run ruff format --check tergite_twin dev examples docs`
6. Create the merge request!

### Issues and bug reports

Good bug reports can make it way easier for a developer to solve the issue.
A good bug report tends to contain:

- A quick summary and/or background
- Provide steps to reproduce the error
    - Be specific!
    - Give sample code if you can.
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

### Contact information

Since the GitHub repositories are only mirrors, no GitHub pull requests or GitHub issue/bug reports
are looked at. Please get in touch via
email [contact@quantum.chalmersnextlabs.se](mailto://contact@quantum.chalmersnextlabs.se) instead.

## How to develop

Read [DESIGN.md](./DESIGN.md) first for how the code is laid out.

Install [uv](https://docs.astral.sh/uv/), then clone the repo and install it with its development and test
dependencies, exactly as `uv.lock` pins them:

```bash
git clone https://github.com/tergite/tergite-twin.git
cd tergite-twin
uv sync
```

This installs quantify-scheduler, and the qblox-instruments 0.14 it is for. For qblox-scheduler and 1.3 instead:

```bash
uv sync --no-group quantify-scheduler --group qblox-scheduler
export UV_NO_SYNC=1  # or the next `uv run` brings quantify-scheduler back
```

After changing a dependency in `pyproject.toml`, run `uv lock` and commit `uv.lock` with it; CI installs with
`--locked` and fails on a stale lock.

### Testing

```bash
uv run pytest tergite_twin -n 4
```

| Tests | Where |
| --- | --- |
| a module's | `tergite_twin/tests/`, in a file named after the module |
| end to end, through a schedule compiler and the qcodes driver | `tergite_twin/tests/test_instruments.py` |
| a coupled pair calibrated end to end, coupler, qubits and CZ, from rough guesses to a Bell state, each value against the chip's true one | `tergite_twin/tests/test_calibration.py` |
| the [examples](./examples) and the README's code, run as a user runs them | `tergite_twin/tests/test_examples.py` |
| the docs site's versions and their deployment | `tergite_twin/tests/test_docs.py` |
| shared helpers | `tergite_twin/tests/utils/`, one file per kind |

The end-to-end tests compile real schedules with quantify-scheduler or qblox-scheduler, whichever is installed, by the
names of `tests/utils/compiler.py`; both are test dependencies only: the twin never imports
them, so that it cannot lean on the compiler it tests.

### Documentation

The site is built from `docs/` by [Sphinx](https://www.sphinx-doc.org), in Markdown through
[MyST](https://myst-parser.readthedocs.io):

```bash
uv run --group docs sphinx-build -W -b html docs docs/_build
```

Open `docs/_build/index.html`. A warning fails the build in CI.

- A page is one kind of thing: a tutorial (`get-started.md`), a guide to one task (`guides/`), an explanation
  (`how-it-works.md`, `limits.md`) or reference (`api.md`, made from the docstrings).
- Follow the [Google developer documentation style guide](https://developers.google.com/style): second person, present
  tense, active voice, short sentences.
- Include code from `examples/` with `literalinclude`, as the tests run it.
- A change to what the twin models updates `limits.md`.

GitHub Actions publishes the site from <https://github.com/tergite/tergite-twin>. A push to `main` updates `dev`. A tag
`v*` adds its version and makes the newest release `stable`; a release candidate adds none. Each is a folder of the
`gh-pages` branch, put there by `dev/docs/deploy.sh`; to take a version down, delete its folder there and its entry in
`switcher.json`.

### Lint

`ruff format` formats. `ruff check` lints, with the isort rules (no separate isort); `pylint` checks duplicate
code and function size; `vulture` finds unused definitions. Each has a baseline of the findings that predate it in
`dev/lint/`:

```bash
uv run python -m dev.lint.baseline ruff
uv run python -m dev.lint.baseline ruff --update
```

Replace `ruff` with `pylint` or `vulture` for the other two.

The check fails on a finding the baseline lacks, and on an entry it no longer finds. A commit that fixes a finding
runs `--update` and commits the shorter baseline; no commit adds to it.

`tergite_twin/tests/test_styleguide.py` checks the rules below that a parser can see and the linters cannot: verbs,
booleans, file order, banners, the licence header, `__all__`, type hints, the import layers
(`signals`, `wiring` < `chip`, `sequencer` < `instruments` < `twin`) and qblox-instruments imported in `instruments`
only.
Its baseline is `tests/fixtures/styleguide_baseline.txt`, which only shrinks. A new verb is added to its `VERBS` in
review, never to the baseline.

### Before a merge request

- CI's whole job on a clean checkout of the commit, in a `git worktree`, so that untracked or ignored files
  cannot hide a missing fixture;
- a change to how a Q1 instruction, an NCO or an RF output behaves checked against the Qblox documentation, and
  named in the commit body.

CI (GitLab, mirrored by GitHub Actions) runs on every merge request, on `main` and on tags, on Python 3.12 and
3.13, with each compiler: `uv sync --locked`, `ruff format --check`, the three lint baselines, the docs, then pytest with
coverage.

### Code structure

The conventions are tergite-tuner's, so the two read alike. Code reads like an article: the overview first, the
detail below it.

1. **A function is a composition of functions.** A public function's body is a short sequence of calls, each to a
   function that does one thing and is named for it. Do not extract a step that would be a one-line function.
2. **Callees sit below their callers.** A file runs: constants, public functions in the order a caller uses them,
   then private helpers in the order they are first called.
3. **A comment that labels a phase is a missing function.**
4. **Data is a struct; state gets a class.** A chip's parameters, a wiring or a sequencer's program is a Pydantic
   model, frozen dataclass or named tuple. The twin, its chip and the instrument transports are classes. A class that holds
   only what its single method needs is a function.
5. **Stateless behaviour is a module-level function**, taking explicit arguments. No inheritance used only to share
   behaviour, no ABC with one implementation.
6. **Dependencies arrive as arguments.** A function is given the chip, the wiring or the value it needs.
7. **A library never takes over its host.** No `quit()`, no `matplotlib.use()`, no write to another package's
   globals that outlives the call, no write into the working directory or the installed package. Errors are
   `TwinError`s from `exc.py`.
8. **One home per kind of thing.** qblox-instruments is imported in `instruments/` only; the chip's physics in
   `chip/`, knowing nothing of instruments; what the sequencers do in `sequencer/`, knowing nothing of the chip;
   shared test helpers in `tests/utils/`.
9. **Physics constants are named once**, at the top of the module that owns them.
10. **A reputable library beats our own code.** Write our own only where no library does the job, or where getting
    the behaviour would mean fighting it; the commit says which.
11. **A name says what the thing is.** Variables are nouns, functions verbs, booleans `is_`/`should_`. No `build_*`:
    a constructed thing is a class's constructor, anything else is a `get_*`.
12. **Obvious beats clever.**
13. **A value that is only defined stays where it is used.**

### Style

- **Comments and docstrings earn their place**: the constraint, the gotcha, the *why* the code cannot say.
  One line where one line does. Never narrate the history of a fix.
- **Constants at the top** of the file, after imports. **Module-private helpers at the bottom.**
- **No banner comments** at any indent.
- **Tests**: the name says what is tested; a comment only when the why is not obvious.
- **License header** on every file: copy the block from a neighbouring module, and add a copyright line per
  contributing party. A file taken from another project keeps its notices and says which file it was modified
  from.
- **Type hints** on every public function.

### Commits and changelog

- One logical change per commit.
- Every change users notice gets a [CHANGELOG.md](./CHANGELOG.md) entry under `[Unreleased]`, in
  `Added`/`Changed`/`Fixed`: one or two sentences on what changed and what a user would have hit before. The
  reasoning goes in the commit body.
- [ROADMAP.md](./ROADMAP.md) lists only what is left to do. The commit that finishes an item deletes it there, and one
  that finds or leaves a gap adds it.
- Versions are `{year}.{month}.{patch}`. A release sets the version in `pyproject.toml`, runs `uv lock`, and
  dates the `[Unreleased]` section.

### Releases

Push a tag `v{version}` of the commit that made the release. Once the tests pass, GitHub Actions builds the package,
checks that the tag is its version, runs it as installed, publishes it and makes a GitHub release of the change log's
section. Then it adds the version to the [documentation site](#documentation).

The repository's settings, under Secrets and variables > Actions, say where it publishes:

| Variable, when `true` | Publishes to | With the secret |
| --- | --- | --- |
| `SHOULD_PUBLISH_TO_STAGING` | [Test PyPI](https://test.pypi.org) | `TEST_PYPI_API_TOKEN` |
| `SHOULD_PUBLISH_TO_PROD` | [PyPI](https://pypi.org) | `PYPI_API_TOKEN` |

Without either, a tag makes the GitHub release alone. A release candidate, `v{version}-rc.{n}`, publishes as a
pre-release, which `pip` takes only when asked.

## License

When you submit code changes, your submissions are understood to be under the
same [Apache 2.0 License](./LICENSE.txt) that covers the project. Feel free to contact the maintainers if that's a
concern.

### Contributor License Agreement

Before you can submit any code, all contributors must sign a
contributor license agreement (CLA). By signing a CLA, you're attesting
that you are the author of the contribution, and that you're freely
contributing it under the terms of the Apache-2.0 license.

The [individual CLA](https://tergite.github.io/contributing/icla.pdf) document is available for review as a PDF.

Please note that if your contribution is part of your employment or
your contribution is the property of your employer,
you will also most likely need to sign a [corporate CLA](https://tergite.github.io/contributing/ccla.pdf).

All signed CLAs are send by email
to [contact@quantum.chalmersnextlabs.se](mailto://contact@quantum.chalmersnextlabs.se).

## References

This document was adapted from [a gist by Brian A. Danielak](https://gist.github.com/briandk/3d2e8b3ec8daf5a27a62) which
was originally adapted from the open-source contribution guidelines
for [Facebook's Draft](https://github.com/facebook/draft-js/blob/a9316a723f9e918afde44dea68b5f9f39b7d9b00/CONTRIBUTING.md)
