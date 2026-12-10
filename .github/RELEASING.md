# Publishing the package and documentation

The repository has two workflows. `pypi.yml` builds and tests Python packages,
then publishes them when a GitHub release is published. `docs.yml` checks the
MkDocs site and deploys documentation from the default branch.

## Set up GitHub Pages

In the repository, open **Settings → Pages → Build and deployment** and choose
**GitHub Actions** as the source. The documentation workflow reads the site's
configured URL, including any custom domain, before building it.

Pull requests build the documentation without deploying it. Changes to the
documentation on the default branch build and deploy the site. Use
**Actions → Documentation → Run workflow** to deploy it manually from that
branch.

## Set up PyPI publishing

Create a GitHub environment named `pypi` under **Settings → Environments**.
Then configure a GitHub Actions trusted publisher on PyPI:

| Field | Value |
| --- | --- |
| PyPI project | `jax-pacmap` |
| Repository owner | The GitHub user or organisation that owns this repository |
| Repository name | This repository's name |
| Workflow filename | `pypi.yml` |
| Environment name | `pypi` |

For an existing project, use its **Publishing** settings. For a first release,
add a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
through your PyPI account's **Publishing** page. The workflow uses
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/),
so no PyPI API token is needed in GitHub secrets.

## Publish a release

1. Set the same new version in `pyproject.toml` and
   `src/jax_pacmap/__init__.py`. Update the version in `CITATION.cff` and
   `docs/assets/citations.bib` to match.
2. Commit the release changes and publish a GitHub release with a matching tag,
   such as `v0.1.0` for version `0.1.0`.
3. Check the **Python package** workflow. It builds the source distribution and
   wheel, checks their metadata, and tests the installed wheel on Python 3.10,
   3.11 and 3.12 before publishing the checked files to PyPI.

The release tag must match the package version. Each PyPI release needs a new
version. Ordinary pushes, pull requests and manual workflow runs build and test
the package without publishing it.

After the first successful PyPI release, users can install the package with:

```bash
python3 -m pip install jax-pacmap
```

Hardware extras use the same names as source installations, for example
`python3 -m pip install 'jax-pacmap[cuda12]'`.
