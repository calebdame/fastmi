# Releasing

Releases are published to PyPI by `.github/workflows/release.yml` when a tag
`v<version>` is pushed. The workflow uses PyPI trusted publishing (OpenID
Connect), so no API token is stored in the repository.

## One-time setup

1. On PyPI, open *Your account → Publishing* and add a **pending publisher**
   (it turns into a regular trusted publisher on the first upload, which also
   creates the project):
   - PyPI project name: `pymutualinfo`
   - Owner: `calebdame`
   - Repository name: `pymutualinfo`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
2. On GitHub, the repository has an environment named `pypi` whose
   deployments are restricted to tags matching `v*`. Optionally add yourself
   as a required reviewer under *Settings → Environments → pypi*, so that
   every publish waits for approval.

## Cutting a release

1. Set `version` in `pyproject.toml` (and the `__version__` fallback in
   `pymutualinfo/__init__.py`) and move the `## Unreleased` entries in
   `CHANGELOG.md` under a `## <version> (<date>)` heading; merge to `main`.
2. Tag the merge commit and push the tag:

   ```bash
   git checkout main && git pull
   git tag v0.2.0
   git push origin v0.2.0
   ```

3. The workflow checks that the tag matches the `pyproject.toml` version,
   builds the sdist and wheel, runs `twine check`, runs the test suite against
   the installed wheel, publishes to PyPI (after environment approval, if
   configured) and creates a GitHub release with the built files.

A tag that does not match the package version fails the build job before
anything is published. PyPI never accepts the same version twice: to fix a bad
release, bump the version and tag again.

## Checking a build locally

```bash
python -m pip install build twine
python -m build
twine check --strict dist/*
```

The wheel contains the `pymutualinfo` package and the deprecated `fast_mi` alias.
The research and benchmark code stays in the repository and is not part of
the sdist or the wheel.
