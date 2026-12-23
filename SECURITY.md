# Security Policy

## Supported versions

Security fixes are released on the newest `vX.Y.Z` tag of `main` and on
crates.io. Please upgrade to the newest release before you report a problem
that `CHANGELOG.md` already lists as fixed.

## Reporting a vulnerability

Please do not open a public GitHub issue for a vulnerability that is not fixed.
Write to the maintainer, Rohit Goswami, at `rgoswami@ieee.org` and include:

- the affected version, tag or commit;
- the steps that reproduce the problem, or a minimal example;
- the effect you observed and, if you have one, a proposed fix.

A report is answered within two working days and gets a first assessment within
five working days.

## Scope

In scope are memory-safety problems that the safe Rust interface, the
documented C interface (`include/rgflux.h`) or the Fortran module `rgflux` can
reach, and unsound `unsafe` blocks behind the surface callbacks and the session
adapters.

Out of scope is use of the C interface outside its contract, such as a callback
that writes past its buffers or a length that does not match its array.
