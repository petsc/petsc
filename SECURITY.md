# Security Policy

## Supported Versions

Security fixes are provided only for the most recent version of PETSc. Older
versions are not supported; please upgrade to the latest release from
<https://petsc.org/release/download>.

## Reporting a Vulnerability

Avoid any public channels for security reports. Instead, use one of these
private channels:

- Email <petsc-maint@mcs.anl.gov> (private list, no public archives).
- Create an issue in the [PETSc GitLab issue tracker](https://gitlab.com/petsc/petsc/-/issues/new)
  and mark it **confidential** before you submit it.

Please include the affected PETSc version or commit, a minimal reproducer, and
the platform (OS, MPI implementation, compiler). See the
[bug report guidelines](https://petsc.org/release/community/mailing/) for
additional details.

## What to Expect

We will acknowledge your report, typically within a few business days, and
keep you informed of our progress. Security fixes are merged to the
[`release` branch](https://petsc.org/release/developers/contributing/developingmr)
first and appear in the next patch release; confidential issues are disclosed
publicly only after a fix is released.
