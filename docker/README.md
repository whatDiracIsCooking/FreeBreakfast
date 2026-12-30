# Docker — the images

This directory holds the images and the script that builds them. The one
front end onto them is the devcontainer (`.devcontainer/<variant>/`, driven by
`devtools/devcontainer.sh`): a long-lived container per worktree, with its own
volumes and CPU bounds, in which `devtools/test.py` runs the gates.
`devtools/cross-backend-check.sh` also runs one of them one-shot, by
`docker run`, when this machine lacks the other backend's toolchain.

The batch front end that sat here, `docker/compose.yaml`, built and tested the
C++ tree; it went with that tree's tooling, and lives on at the `cpp-final`
tag.

## Build the Image

Four files beside this one, in a diamond:

```
                Dockerfile.base          the vendor-neutral C++23 toolchain
                 /           \
  Dockerfile.cuda             Dockerfile.hip
            |                       :
  Dockerfile.combined ..............:  (reuses the HIP install scripts, not the image)
```

`Dockerfile.cuda` is what `.devcontainer/cuda/devcontainer.json` builds.

**They chain by tag, not by stage.** A child opens with
`FROM ${PARENT_IMAGE}`, so its parent has to be built and tagged first —
`./build.sh` is what walks the chain, and is the way to build any of them:

```bash
docker/build.sh cuda        # base, then cuda -> free-breakfast:cuda and free-breakfast:latest
docker/build.sh hip         # base, then hip  -> free-breakfast:hip
docker/build.sh combined    # base, cuda, then combined -> free-breakfast:combined
docker/build.sh base        # just the toolchain -> free-breakfast:base
```

It takes the tag prefix from `PROJECT_NAME` in `devtools/config.sh`, so
`free-breakfast:latest` is always one of the two tags the CUDA image gets. Run it from anywhere; the context is always the
repo root, because the files read `pyproject.toml`, `uv.lock` and the
`docker/install-*.sh` scripts relative to it.

Anything after the target is passed through to every `docker build` in the
chain, and any build arg set in the environment is forwarded to the file that
declares it — so widening the CUDA architecture for a mixed fleet is:

```bash
CUDA_ARCH="80;86;90" docker/build.sh cuda
docker/build.sh cuda --no-cache --progress=plain   # flags reach every step
```

`BUILD_DRY_RUN=1` prints the `docker build` commands without running them.

By hand is still fine, as long as you build the parent yourself first:

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.base -t free-breakfast:base .
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.cuda -t free-breakfast:latest .
```

Skip that first line and docker does not fall back to building the parent — it
tries to *pull* it, and fails with `pull access denied for free_breakfast, repository
does not exist`, which reads like a registry problem rather than a missing local
build. `docker/Dockerfile.base`'s header has the rest of the reasoning.

### Claude Code is pinned, and bumped on purpose

Each GPU file ends with `docker/install-claude-code.sh`: Node 22 from
nodesource, then `npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}`,
then a `test` that what landed is what was asked for — a typo'd dist-tag fails
the build instead of quietly installing something else.

```bash
devtools/claude-version.sh              # pinned / registry / installed here
devtools/claude-version.sh --apply      # rewrite the pin to the registry's latest
devtools/claude-version.sh --apply 2.1.300
devtools/claude-version.sh --rebuild    # ...and rebuild the images already built here
```

`ARG CLAUDE_CODE_VERSION` is declared in **all three** GPU files — the third
version to bump in more than one place, after `ROCM_VERSION` and `GPU_TARGETS`
— which is why `devtools/claude-version.sh` exists, and why `doctor.sh` warns
when the three disagree or have fallen behind the registry.

**It is deliberately not in `Dockerfile.base`.** A bump there invalidates the
CUDA toolkit and the ~30GB ROCm install below it, plus the three `/opt`
dependencies `base` compiles; at the leaves it is one ~10s layer.

This replaced the `claude-code` devcontainer feature, whose `install.sh`
npm-installs an **unpinned** `@anthropic-ai/claude-code` into a layer that is a
permanent cache hit. `devcontainer-lock.json` pins that feature's digest, not
the version it installs: measured on this box before the change, four images
off one lockfile carried claude 2.1.197 (×3, built over three days) and 2.1.289
— the version was a function of build date, and nothing reported it.

### The Antigravity CLI is pinned too — by *release*, not version

Each GPU file also ends with `docker/install-agy.sh`, which installs Google's
Antigravity CLI as `/usr/local/bin/agy`: download the pinned tarball, verify its
sha512, extract the one binary, then check `agy --version` and that `agy` on
`PATH` is the copy just installed. A 404 or a renamed archive member fails the
build rather than producing a container with no `agy` in it.

```bash
devtools/agy-version.sh              # pinned / upstream / installed here
devtools/agy-version.sh --apply      # rewrite the pin to upstream's current release
devtools/agy-version.sh --apply 1.3.3-5524738307653632
devtools/agy-version.sh --rebuild    # ...and rebuild the images already built here
```

**The pin is a release id — `1.3.3-5524738307653632` — and two lines, not one.**
Upstream's updater endpoint serves only the *current* release, so a version on
its own is not addressable the way `claude-code@2.1.296` is; what is addressable
is the storage URL, whose path carries the version plus an opaque build id. So
`ARG AGY_RELEASE` pins that segment and `ARG AGY_SHA512` pins the tarball it
names, `install-agy.sh` verifies the hash, and `agy-version.sh --apply` rewrites
both in all three files. The build then needs no manifest at all: an upstream
release neither changes what the image installs nor breaks the build.

Two consequences worth knowing:

- **Rolling back needs a release id you already have** — a previous value of the
  pin, which is in git. Upstream publishes no index of older releases.
  `--apply <release>` downloads that tarball to hash it (~60MB), because the
  manifest carries a hash for the current release only.
- **`ENV AGY_CLI_DISABLE_AUTO_UPDATE=1` is load-bearing.** `agy` self-updates in
  the background during normal runs, which would walk the container away from
  its pin; the binary is root-owned so the attempt fails anyway, but failing
  quietly on every run is not the same as not being attempted. This is the same
  decision as `autoUpdates: false` in `.devcontainer/seed-claude-config.sh`.
  Bump with `devtools/agy-version.sh`, not `agy update`.

`Dockerfile.combined` runs the script on top of the `cuda` image, which already
ran it, and the binary is 214MB — so `install-agy.sh` **inherits** a copy that is
already at the pinned release instead of laying down a second 214MB layer. The
early exit is keyed on the version matching, so a `combined` pinned to something
other than its parent still gets its own.

`agy`'s own config lives in `$HOME/.gemini`, which no image provides. The
devcontainer binds the host's copy — `HOST_MOUNTS` in `devtools/config.sh`, see
`.devcontainer/README.md`.

### The `-ci` variants, and the registry

Three more environment knobs turn a local build into a published one. Only an
image-publishing workflow would set them, to publish the two images CI would
pull — route B in `.github/workflows/ci.yml`'s `cpp` job comment, which this
repo has not added yet:

```bash
IMAGE_TAG_SUFFIX=-ci IMAGE_REGISTRY=ghcr.io/<owner> BUILD_PUSH=1 \
  ROCM_PRUNE=1 docker/build.sh hip      # -> free-breakfast:hip-ci, pushed to GHCR
```

| knob | effect |
|---|---|
| `IMAGE_TAG_SUFFIX` | appended to every tag in the chain (`free-breakfast:hip-ci`) |
| `IMAGE_REGISTRY` | adds `<registry>/free_breakfast:<tag>` as a second tag |
| `BUILD_PUSH=1` | pushes the **final target's** registry tags, not its parents' |

`:latest` is dropped when a suffix is set — `free-breakfast:latest-ci` would be a lie,
since `latest` must keep meaning the full CUDA dev image. Parents are not pushed because a child image is
self-contained; publishing `:base` too would upload 1.45GB nothing pulls.

**`ROCM_PRUNE=1` drops the bulk of ROCm that only a running kernel needs** —
Tensile/rocFFT kernel objects, composable-kernel archives and rocalution, none
of which a *compile* links. `docker/install-rocm.sh` carries the measured list
and the reason each entry is safe.

Note `CMakeLists.txt` leaves `WWR_WITH_COMP`/`WWR_WITH_TENSOR` at wwr's
**OFF**, so hipCOMP and hipTENSOR are not required at configure time and are
not installed here. Turn one of those options on and the matching library has
to be added to this image in the same change — and re-checked against the
prune list, since pruning a library `find_package` now needs would fail at
configure. `WWR_WITH_CCL` it forces **ON** (`fb-core-gpu` links the
collectives), so RCCL is required, and `docker/install-rocm.sh` keeps it off
the prune list.

It is an **optimisation**, worth ~13GB less to pull on every CI run and a
3-minute push instead of many. It is not what makes a HIP job possible: a
GitHub-hosted runner has a 145GB root with 86GB free before any cleanup, so the
unpruned image fits too. (This paragraph previously claimed otherwise, on an
estimate the first real run disproved.)

It has to happen inside that script's own `RUN`. Layers are additive, so an
`rm` in a later layer hides the files and frees nothing; `:hip` and `:hip-ci`
are therefore two full installs rather than a shared layer plus a delta.

## Documents

`Dockerfile.base` installs a TeX engine and PDF-to-text tools, so every image
(`cuda`, `hip`, `combined`) has them. The design notes are LaTeX, and before
these were installed a corrected `.tex` could not be rebuilt in the container:
there is no sudo, and a hand-unpacked TeX Live lived in the writable layer,
which a `devcontainer.sh rebuild` wipes.

| Package | Why |
|---|---|
| `texlive-latex-base` | `pdflatex` itself |
| `texlive-latex-recommended` | microtype, booktabs, hyperref |
| `texlive-latex-extra` | the rest of what the notes load; most of the ~305 MB |
| `texlive-fonts-recommended`, `lmodern` | the fonts the notes use |
| `texlive-science` | `algorithm` and `algpseudocode`, used by the Hessian notes |
| `poppler-utils` | `pdftotext`, `pdftoppm`, `pdfinfo`: check a built PDF, or read a paper, as text or images |
| `mupdf-tools` | `mutool draw -F txt`, which also gets text out of PDFs `pdftotext` handles poorly |

Run `pdflatex` twice so the cross-references resolve. `devtools/doctor.sh`
lists `pdflatex` and `pdftotext` as optional tools: they are missing on a bare
host, and that is not an error.

## Rust

`Dockerfile.base` installs a stable Rust toolchain, pinned by `RUST_VERSION`,
with `rustfmt`, `clippy`, `rust-src` and `rust-analyzer`: what the
workspace builds and tests with, and the gates' cargo half. A rustup run by hand inside a container installs into `~/.cargo`
and `~/.rustup`, which sit in the writable layer, so the next
`devcontainer.sh rebuild` deletes them.

It lives in `/opt/rust` (`RUSTUP_HOME=/opt/rust/rustup`,
`CARGO_HOME=/opt/rust/cargo`, whose `bin` is on `PATH`) rather than a home
directory. The tree is owned by uid 1000, so `rustup component add` and
`cargo install` work as the container user. Anything they add is still in
the writable layer: put a component you need every time in the Dockerfile.
`devtools/doctor.sh` lists `cargo` as an optional tool.

The stable toolchain also carries `llvm-tools`, with `cargo-llvm-cov` and
`cargo-mutants` built `--locked` at `CARGO_LLVM_COV_VERSION` and
`CARGO_MUTANTS_VERSION`. Neither needs nightly, and coverage and mutants
should measure the compiler that builds the release.

Beside it sits **the pinned nightly toolchain**, `RUST_NIGHTLY` (a dated
`nightly-YYYY-MM-DD`, named in the container by `FB_RUST_NIGHTLY`), with
`miri`, `rust-src` and `rustfmt`. It exists for the three things stable
cannot do: Miri, `-Zsanitizer=address` for the weekly ASan leg, and
`rustfmt.toml`'s unstable import options. It is never the default, and the
format check is the one gate on it: `cargo +$FB_RUST_NIGHTLY miri test`,
and `devtools/test.py cargo-lint --fmt-only`, which reads the date from
`Dockerfile.base`. Call it "the
pinned nightly toolchain", never bare "nightly": `devtools/test.py nightly`
is a test run, on stable. Move the date on purpose, to one that ships every
component (rustup fails the build if one is missing), check the sanitizers
still run on it, and reformat with `devtools/format.sh`: a rustfmt of
another date may lay a file out differently.

Miri's sysroot is built in the image at `MIRI_SYSROOT=/opt/rust/miri-sysroot`.
`cargo miri` would otherwise build one into `~/.cache/miri` at first use, in
the writable layer. `devtools/doctor.sh` reports `cargo llvm-cov`,
`cargo mutants` and Miri on the pinned nightly toolchain.

## Requirements

- Docker with BuildKit support
- NVIDIA Container Toolkit (for GPU access)
