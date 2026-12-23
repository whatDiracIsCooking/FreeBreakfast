# Developing on a cloud GPU VM

A rented single-GPU VM (a Lambda on-demand 1× A100, 1× H100, 1× A10 or
1× GH200, or anything like it) runs the same CUDA devcontainer as the workstation. Nothing
about the build or the tiers changes; `devtools/gpu-vm-setup.sh` does the
host-side setup a fresh VM is missing, then builds and starts the container.
Everything is built inside that container, so the VM's host needs no SDK:
the image carries the toolkit and NCCL (`libnccl-dev`,
`docker/install-cuda.sh`), which the CMake project needs to configure
and every linking crate links, although a run on one GPU makes no
communicator.

This is the **CUDA half only**. There is no AMD card on these VMs, so the HIP
runtime tier stays on the workstation. `devtools/cross-backend-check.sh` still
works on the VM, because it only compiles.

## Picking an instance

| GPU | sm | Use it for |
|---|---|---|
| H100 (SXM or PCIe) | 90 | fp64-heavy work: the slow cases, gradient and Hessian validation |
| A100 (40 or 80 GB) | 80 | the same at a lower price; exactly WarpWraps' floor |
| A10 | 86 | another 3080-class card: more parallel capacity, no fp64 gain |
| GH200 | 90 | an H100 behind a 72-core ARM (Grace) CPU; see "On a GH200" below |

Do not use these:

- **V100 and RTX 6000 (Turing).** They are below the sm_80 floor, so the tree
  does not configure. `gpu-vm-setup.sh` and `doctor.sh` both refuse them.
- **Multi-GPU instances, for the gates.** The devcontainer pins every
  card (`devtools/devcontainer.sh` adds a `--device=` per card the host has),
  and the Rust rebuild's `num_gpus` runs use them all. But the GPU lock in
  `devtools/lib.sh` (`with_gpu_card`, and `devtools/test.py`'s `Card`) holds
  one whole card per run and admits device 0 of each backend alone, so the
  gates run a 2×/4×/8× box as a 1× box. The collectives between cards
  need a `/dev/shm` larger than docker's 64 MiB, which the devcontainer's
  `--shm-size=1g` gives (`.devcontainer/cuda/devcontainer.json`).

Pick an Ubuntu image that ships Docker and the NVIDIA container toolkit
(Lambda Stack or GPU Base). The image is CUDA 13, so the host driver must be
R580 or newer. The script checks this before doing anything else, because an
older driver means the container refuses to start.

## Bring-up

Make the VM its own SSH key and its own GitHub token. Give the token
fine-grained access to this repository only: contents, pull requests and
issues read/write; actions and commit statuses read. A short expiry is fine,
and you can revoke it without touching your workstation's token.

Then, from the workstation host (it needs `ssh` and `rsync`, which the
image does not carry):

```bash
devtools/vm.sh up ubuntu@<vm-ip>      # asks for the VM's token
devtools/vm.sh shell ubuntu@<vm-ip>   # into the VM's devcontainer
devtools/doctor.sh                    # inside, as on the workstation
devtools/test.py pr --preset default
```

`up` writes this checkout's git identity into the VM's global config (a
GitHub noreply address, or it refuses), clones to `~/fb/main`, copies this
checkout's Claude Code memory to the VM's project key, sends the kernel
object cache when the cards match (below), and runs
`devtools/gpu-vm-setup.sh` there with the token in its environment, so the
container is created with it. The script's header says how each step is
done; to do one by hand, read it there. Claude Code keys its memory on the
project path, every non-alphanumeric character a `-`, so the VM's checkout
at `~/fb/main` is `-home-ubuntu-fb-main`.

`up` is rerunnable, and so is the setup script alone, on the VM: after
fixing whatever it stopped on, and after a reboot. The setup runs `rebuild`,
which recreates the container and needs `GH_TOKEN` exported again (`up`
asks for it). Once the container exists, `devtools/devcontainer.sh up` on
the VM is enough. `--root` puts the checkout elsewhere; keep it a
`<root>/main`, since `devtools/worktree.sh` makes sibling worktrees next to
`main/`.

The `default` preset compiles for `native`, so the binary targets whichever
card the VM has. Neither `CUDA_ARCH` in the image nor anything else needs
editing. Claude Code is in the image: run `claude` inside the container and
log in once; the login lives in the VM's `~/.claude`, which is bind-mounted.

## Seeding the kernel object cache

A fresh VM builds cold. `devtools/vm.sh up` sends `.build-object-cache`,
the kernel libraries' `.cu` objects (the slow half of a cold build, a few
hundred MB), when the VM's processor and card arch are the workstation's;
`devtools/vm.sh cache <vm>` sends it alone. Every `.cu` of a kernel library
is compiled through `devtools/gpu-object-cache.sh`
([`gpu_layer.md`](gpu_layer.md), "Build"), which keys an object on content,
the nvcc version, the host processor and, under the `native` preset, the
card's resolved arch (the salt in the root `CMakeLists.txt`), never on a
path. So it hits wherever the checkout sits: a 3080 store serves an A10
(both sm_86), and an A100, an H100 or a GH200 would miss every entry, so
nothing is sent there. The crates' `target/` is rebuilt on the VM, through
sccache by default ([`build.md`](build.md), "Build and test"), whose cache
there starts empty; the CMake project uses no sccache.

## Teardown

Before terminating, from the workstation host:

```bash
devtools/vm.sh down ubuntu@<vm-ip>
```

It lists what would be lost on the VM: uncommitted changes in any worktree
(submodules included), branches with commits `origin/main` lacks (by `git
cherry`, so a rebase-merged branch is not reported), submodule commits on no
remote branch, and stashes. It copies every Claude memory directory on the VM
into `.temp/vm-memory-<date>/` and lists how the VM's copy differs from this
checkout's. It merges nothing: a VM file may be an older copy, and a file the
host lacks may have been deleted on purpose. Then, by hand: `/logout` in the
VM's Claude, terminate it (check the console shows no filesystem left
attached, which bills), revoke its token, and `ssh-keygen -R <vm-ip>`.

## What the setup script handles

`devtools/gpu-vm-setup.sh`, which `up` runs on the VM, checks each of
these ways a fresh VM fails, in this order:

1. **The card.** It must be present, at compute 8.0 or higher, and the only one.
2. **The driver's CUDA ceiling** against `docker/Dockerfile.cuda`'s
   `CUDA_VERSION`. The script stops here rather than installing a driver:
   upgrading the driver needs a reboot, and driver packaging is the VM image's
   business.
3. **Docker.** The script adds you to the `docker` group and reruns itself
   under it. It then proves `--gpus all` works by running `nvidia-smi` in a
   throwaway container, and wires the NVIDIA runtime into Docker when the
   toolkit is installed but not configured.
4. **Host tools.** It installs Node 22 (`devcontainer.sh` runs the
   devcontainer CLI through `npx`) and `uv`.
5. **`~/.claude` and `~/.claude.json`.** The devcontainer bind-mounts both,
   and Docker would otherwise create the missing `.json` as a root-owned
   directory.

One more check lives in `devtools/devcontainer.sh` itself, because it applies
on any headless host: before `up` and `rebuild` it creates `/dev/nvidia-uvm`
and `/dev/nvidia-uvm-tools` with `nvidia-modprobe` if they are missing. The
driver creates them on first CUDA use, so a fresh or rebooted VM often has
neither, and the devcontainer's `--device=` lines then make `docker run` fail.

## What is different from the workstation

- **Timings.** The five-minute gate budget and the slow cases' cutoff
  ([`testing.md`](testing.md), "Slow cases") are measured on the
  workstation's 3080. An A100 or H100 runs the fp64 cases far faster, so a
  case that looks cheap there may not be cheap on the 3080. Read a case's
  time against the 3080 before moving it in or out of the slow set.
  Benchmark numbers do not transfer either way.
- **Build parallelism.** A 1× H100 or A100 VM has 26 to 30 vCPUs and over
  200 GiB of memory. `BUILD_JOBS` (default 12) is capped for memory, not
  cores, so `BUILD_JOBS=24 devtools/test.py pr` is safe there.
- **Nothing survives termination.** These VMs are terminated, not stopped,
  and the root volume goes with them: the images, the build directories,
  the object cache and the `~/.claude` login. Push branches before you terminate.
  A first try needs no persistent filesystem. If you keep coming back, one
  saves a rebuild per VM, but **decide at launch**: Lambda attaches a
  filesystem only when the instance is created, and only in its own region.
  On it, keep `~/.claude` (a symlink keeps the login and memory). Keep build
  directories, cargo's `target/`, Docker's data and the checkout on the local
  disk: a build on NFS is slow.
- **On a GH200** the host and the images are aarch64. `Dockerfile.base` and
  `Dockerfile.cuda` build natively there (BuildKit's `TARGETARCH` picks the
  arm64 CMake, Ninja and sccache and NVIDIA's `sbsa` repo), with two
  differences. The image has no `agy`: its pin is the linux-x64 tarball, and
  `doctor.sh` notes the absence rather than warning. And the crates are built
  without `+fma` there: `.cargo/config.toml` sets it for x86-64 alone. Rust
  never fuses a multiply and an add on its own, so the arithmetic is the
  same; glibc's libm on aarch64 is not guaranteed to round `exp` and `sqrt`
  identically, and does not: the atomic SCF lands up to 1.7e-12 from the
  x86-built stamps. So `fb-stamps`' `baked_matches_computed_for_hco` and
  `fb-tools-stamps`' stamp checks hold each element to 1e-9, the atomic
  SCF's stopping tolerance, rather than to the bit, on every architecture,
  since the stamps may be generated on either (`data/sad/README.md`). Grace's 72 cores and large memory take a much higher `BUILD_JOBS`
  than the H100 VMs.
- **Credentials live on rented hardware.** Give the VM a fine-grained
  `GH_TOKEN` scoped to this repository, not your general-purpose one.

## Not done yet

- **A prebuilt image.** Every new VM builds `Dockerfile.base` and
  `Dockerfile.cuda` from scratch. `docker/build.sh` can already tag and push
  to a registry (`IMAGE_REGISTRY`, `BUILD_PUSH`). What is missing is a
  published image and a pull path for the devcontainer.
- **The gates on several cards.** The devcontainer pins every card, but a
  gate admits device 0 of its backend alone; see "Picking an instance",
  above.

`devtools/gpu-combined.sh` is a different thing: it sets up the
**GPU-less** claude.ai cloud environment of that name, without containers.
It installs nvcc and hipcc, cargo, and a uv Python with a shared libpython
for PySCF through PyO3: what the host-only packages under `experimental/`
(the dynamics driver) need. It installs none of the SDK libraries the CMake
project links, so no crate that links builds there and no device case runs.
