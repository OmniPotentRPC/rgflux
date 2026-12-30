# Contributor guide

## Repository layout

`src/` contains the Rust library. The public method modules are `pafi`,
`ohtst`, `hyperplane`, `ffs`, `opes`, `network`, `kappa`, `stats`, and
`engine`.
Optional engine adapters live below `src/engine/`. `src/capi/` is the C ABI
of `include/rgflux.h`, which hosts load at run time: within one ABI major the
wire layouts are frozen, and `rgflux_ops_t` and `rgflux_caps_t` grow at their
end. Integration tests are in `tests/`. Canonical documentation sources are
Org files in `docs/orgmode/`.
Files in `docs/source/` are Sphinx support files and exported documentation
is generated during the documentation build. CI helpers are in `ci/`.

## Build and test

Use the toolchain selected by `rust-toolchain.toml`.

```sh
cargo build --locked
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
```

Feature gated engines need their external libraries. The default, `capi`,
`rgpot`, and `rgpot-session` feature combinations can be checked without
them. `rgpot-session` needs the `capnp` command at build time:

```sh
cargo check --locked --features rgpot
cargo check --locked --features rgpot-session
cargo check --locked --features capi,rgpot,rgpot-session
```

The `rgpot` feature compiles rgpot's `EAMTablePot` for
`RgpotSurface::from_eam_table_file` and `from_eam_table_memory`. Set
`RGPOT_DIR` to the rgpot repository root or its `CppCore` directory, or
run `ci/fetch_rgpot_cpp.sh`, which fetches the pin. When `RGPOT_DIR` is
unset, the build uses that fetched tree when it is already at the pin,
and otherwise reuses an existing cargo git checkout of the pin.

## Documentation

Edit the existing page in `docs/orgmode/`. Do not edit exported RST output.
Every public Rust item, field, variant, and method needs a reference entry.
Method documentation also needs a runnable example, the estimator equations,
and verified literature citations where applicable.

Run the documentation checks:

```sh
python3 docs/check_paths.py
python3 ci/check_public_api_docs.py
python3 ci/check_links.py
python3 ci/check_metadata.py
pixi run --locked -e docs docbld
ci/check_rustdoc.sh
```

`pixi run --locked -e docs docbld` exports `docs/orgmode/` through
`meerkat.sphinx_site`, builds the rustdoc tree with every feature, builds
the Sphinx site with warnings as errors, copies `target/doc`, or `doc` under `CARGO_TARGET_DIR` when that is set, into `rustdoc/`,
and writes `llms.txt` and `llms-full.txt` beside the HTML output. A push to
`main` publishes `docs/build` to the `gh-pages` branch, which GitHub Pages
serves at <https://rgflux.rgoswami.me/>.

## Public configuration convention

Public configuration structs are marked `#[non_exhaustive]`. Construct them
with `Default::default()` or a named constructor, then use chainable
`#[must_use]` `with_*` methods. Do not require downstream users to write a
struct literal. A setter for `Option<T>` accepts `impl Into<Option<T>>`, so a
bare value sets `Some(value)` and `None` clears it. New configuration fields
must have a documented default, validation rule, setter, reference entry, and
test coverage.

## Commit messages

Use Conventional Commit subjects such as `docs: complete the API reference`
or `ci: verify generated documentation`. Keep subjects at 72 characters or
fewer and wrap body text at 72 columns. Describe one logical change per
commit. Do not add generated attribution or signoff trailers.
