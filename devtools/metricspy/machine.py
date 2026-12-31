"""What a run left and where it ran: pytest's junit cases, and the probe of
the card, the toolchain and the host.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

# --- the run's own outputs --------------------------------------------------

# The property a pytest case's report carries when its generator reruns
# waited for their lock, in seconds (tests/pytest/rerun.py's WAIT).
RERUN_WAIT = "rerun_wait"
# Its STORED, and what that says of a case the store answered.
RERUN_STORE = "rerun_store"
ANSWERED = "answered from the store: passed at "


def _seconds(value: object) -> float:
    """JUnit's "0.012", as a number."""
    text = str(value or "0").strip().removesuffix("s")
    try:
        return round(float(text), 6)
    except ValueError:
        return 0.0


def _pytest_node(file: str, classname: str, name: str) -> str:
    """A pytest node id from xunit1's file, classname and name: the classname
    is the module's dotted path, then any class."""
    module = file.removesuffix(".py").replace("/", ".")
    rest = classname[len(module) :].lstrip(".") if classname.startswith(module) else ""
    return "::".join([file, *([rest.replace(".", "::")] if rest else []), name])


def junit_cases(path: Path) -> list[dict]:
    """Every case of pytest's --junitxml report, named by its node id (from
    the `file` attribute junit_family=xunit1 writes), with binary `pytest`.
    <failure> or <error> is `fail`; <skipped> is `skip`. A case whose
    generator reruns waited for their lock (its RERUN_WAIT property,
    tests/pytest/rerun.py's) has that `wait`, taken out of its `seconds`;
    one the store of their passes answered has `answered`, the commit of
    the pass."""
    root = ET.parse(path).getroot()
    cases = []
    for case in root.iter("testcase"):
        name = _pytest_node(
            case.get("file", ""), case.get("classname", ""), case.get("name", "")
        )
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            status = "fail"
        elif "skipped" in tags:
            status = "skip"
        else:
            status = "pass"
        seconds = _seconds(case.get("time"))
        waits = [
            _seconds(p.get("value"))
            for p in case.iter("property")
            if p.get("name") == RERUN_WAIT
        ]
        entry = {"name": name, "binary": "pytest", "status": status}
        entry["seconds"] = round(max(seconds - sum(waits), 0.0), 6)
        if waits:
            entry["wait"] = round(sum(waits), 6)
        for p in case.iter("property"):
            said = p.get("value", "")
            if p.get("name") == RERUN_STORE and said.startswith(ANSWERED):
                entry["answered"] = said.removeprefix(ANSWERED)
        cases.append(entry)
    return cases


# --- the machine ------------------------------------------------------------


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        p = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def _cache(build_dir: Path) -> dict[str, str]:
    """CMakeCache.txt's NAME:TYPE=VALUE entries."""
    out = {}
    try:
        text = (Path(build_dir) / "CMakeCache.txt").read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.+-]+):[A-Z]+=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _compiler_version(build_dir: Path, lang: str) -> str | None:
    """CMAKE_<LANG>_COMPILER_VERSION as the configure recorded it: the
    compiler that built this directory, not whichever is first on PATH."""
    for f in sorted(Path(build_dir).glob(f"CMakeFiles/*/CMake{lang}Compiler.cmake")):
        m = re.search(rf'set\(CMAKE_{lang}_COMPILER_VERSION "([^"]+)"\)', f.read_text())
        if m:
            return m.group(1)
    return None


def gpu_info(backend: str) -> dict:
    """The card's name, driver version and VRAM (MiB); None where the vendor
    tool cannot say. The first card: a gate runs on one."""
    info: dict = {"name": None, "driver": None, "vram_mib": None}
    if backend == "cuda":
        out = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if out and out.strip():
            name, driver, vram = (
                [f.strip() for f in out.splitlines()[0].split(",")] + ["", "", ""]
            )[:3]
            info.update(
                name=name or None,
                driver=driver or None,
                vram_mib=int(vram) if vram.isdigit() else None,
            )
        return info
    out = _run(
        [
            "rocm-smi",
            "--showproductname",
            "--showdriverversion",
            "--showmeminfo",
            "vram",
            "--json",
        ]
    )
    try:
        doc = json.loads(out or "")
    except ValueError:
        return info
    cards = [v for k, v in sorted(doc.items()) if k.startswith("card")]
    if cards:
        card = cards[0]
        info["name"] = card.get("Card Series") or card.get("Card series")
        total = card.get("VRAM Total Memory (B)")
        if str(total).isdigit():
            info["vram_mib"] = int(total) // (1024 * 1024)
    info["driver"] = (doc.get("system") or {}).get("Driver version")
    return info


def device_memory(backend: str) -> list[dict]:
    """One sample of every card's memory: `index`, `name`, `used_mib` and
    `total_mib`, the card's whole use, every process's. [] where the
    vendor tool cannot say."""
    cards = []
    if backend == "cuda":
        out = _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        for line in (out or "").splitlines():
            fields = [f.strip() for f in line.split(",")]
            if len(fields) == 4 and all(f.isdigit() for f in [*fields[::2], fields[3]]):
                index, name, used, total = fields
                cards.append(
                    {
                        "index": int(index),
                        "name": name or None,
                        "used_mib": int(used),
                        "total_mib": int(total),
                    }
                )
        return cards
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"])
    try:
        doc = json.loads(out or "")
    except ValueError:
        return cards
    for key, card in sorted(doc.items()):
        used = str(card.get("VRAM Total Used Memory (B)", ""))
        total = str(card.get("VRAM Total Memory (B)", ""))
        if not (re.fullmatch(r"card[0-9]+", key) and used.isdigit()):
            continue
        cards.append(
            {
                "index": int(key[4:]),
                "name": card.get("Card Series") or card.get("Card series"),
                "used_mib": int(used) // (1024 * 1024),
                "total_mib": int(total) // (1024 * 1024) if total.isdigit() else None,
            }
        )
    return cards


def toolchain(build_dir: Path, backend: str) -> dict:
    """clang, CMake and nvcc (CUDA) or hipcc (HIP) versions. The compilers'
    are the build directory's own, read from its configure."""
    cache = _cache(build_dir)
    major = cache.get("CMAKE_CACHE_MAJOR_VERSION")
    cmake = (
        ".".join(
            cache.get(f"CMAKE_CACHE_{p}_VERSION", "0")
            for p in ("MAJOR", "MINOR", "PATCH")
        )
        if major
        else None
    )
    out = {"clang": _compiler_version(build_dir, "CXX"), "cmake": cmake}
    if backend == "cuda":
        out["nvcc"] = _compiler_version(build_dir, "CUDA")
    else:
        hip = _run(["hipconfig", "--version"]) or _run(
            ["/opt/rocm/bin/hipconfig", "--version"]
        )
        out["hipcc"] = hip.strip() if hip else None
    return out


DMI = Path("/sys/class/dmi/id")


def host_name(override: str | None = None, dmi: Path = DMI) -> str:
    """The record's `host`: the machine, named the same way on the host and
    in every container on it, and across a devcontainer rebuild.

    METRICS_HOST (devtools/config.sh, or the environment) wins when set.
    Otherwise the board's vendor and name from DMI (else the system's), which
    a container reads as the host does: /sys/class/dmi/id is world-readable
    there, where the hostname is the container's id and /etc/machine-id the
    image's. Only where DMI says nothing (no /sys, a non-x86 board) is it the
    hostname."""
    if override and override.strip():
        return override.strip()

    def field(name: str) -> str:
        try:
            return (dmi / name).read_text(errors="replace").strip()
        except OSError:
            return ""

    for vendor, name in (
        ("board_vendor", "board_name"),
        ("sys_vendor", "product_name"),
    ):
        if field(name):
            return " ".join(p for p in (field(vendor), field(name)) if p)
    return socket.gethostname()


def probe(build_dir: Path, backend: str) -> tuple[dict, dict]:
    """(gpu, toolchain) for this machine and this build directory."""
    return gpu_info(backend), toolchain(build_dir, backend)
