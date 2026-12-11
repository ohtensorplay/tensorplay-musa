# Releasing

A release is a tag push. `publish.yml` builds the sdist and wheel, checks the
metadata with `twine`, installs the wheel into a fresh environment and runs the
suite against it, creates the GitHub release, downloads those assets back and
installs *those*, and only then uploads through PyPI trusted publishing. PyPI
refuses a second upload of the same version, so the version has to be right the
first time.

## 1. Decide the version

Semantic versioning against the last tag:

```bash
git describe --tags --abbrev=0
```

Breaking change to a documented behaviour → major. New kernels or operators →
minor. Fixes only → patch.

## 2. Update the version

`pyproject.toml` carries the single version source:

```toml
[project]
version = "X.Y.Z"
```

## 3. Tag and push

```bash
git tag -a vX.Y.Z -m "tensorplay-musa X.Y.Z"
git push origin vX.Y.Z
```

The tag name is the version with a `v`. The workflow takes the distribution
version from `pyproject.toml`.

## 4. Watch the two jobs

- `build` — sdist and wheel, `twine check`, a fresh venv that installs the
  wheel and runs the suite against it.
- `release` — GitHub release with the artifacts, a download of those assets,
  a second install from the release, and the PyPI upload.

## Before the first release

PyPI trusted publishing has to be configured once for the project
(`tensorplay-musa`): owner `ohtensorplay`, repository `tensorplay-musa`,
workflow `publish.yml`, environment `pypi`. Without that binding the upload
step is rejected; the GitHub release is still created.
