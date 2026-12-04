#!/usr/bin/env python3
"""Give a BSE JSON basis set the elements it lacks, from another one, in place.

A core-valence set adds tight functions for the core electrons, so the Basis
Set Exchange defines it only for elements that have a core: cc-pCVDZ and
cc-pCVTZ start at lithium. A molecule with a hydrogen in it still needs
shells there, and the convention every program follows is the valence set's:
cc-pCVXZ on H and He *is* cc-pVXZ. This is the step that writes that
convention into the file, so one name covers the molecule:

    tools/basis/bse_download.py cc-pCVDZ -o data/basis --elements 3-18,20 --force
    tools/basis/add_elements.py data/basis/cc-pCVDZ.json \\
        --from data/basis/cc-pVDZ.json --elements 1,2

Each named element's whole entry is copied from the donor: its
``electron_shells`` and its ``references``, which go on citing the donor set,
so the provenance of every shell travels with the file. Nothing else in the
document changes but ``function_types``, which gains any type the copied
shells bring, and ``revision_description``, which gains a note naming the
donor and the elements. The elements come out in ascending Z, as BSE writes
them.

An element the document already has is refused, never overwritten: the
target's own shells are the set, and replacing them would make it another
one. So a second run fails rather than changing the file, and
download-then-add reproduces a file byte for byte. The output format is
``bse_download.py``'s. Standard library only.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path


class AddError(ValueError):
    """The request cannot be carried out on these two documents."""


def parse_elements(text: str) -> list[int]:
    """``"1,2"`` or ``"1-2,5"`` as a sorted list of atomic numbers."""
    numbers: set[int] = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        try:
            low = int(first)
            high = int(last) if last else low
        except ValueError as exc:
            raise AddError(f"'{part}' is not an atomic number or a range") from exc
        if low < 1 or high < low:
            raise AddError(f"'{part}' is not an atomic number or a range")
        numbers.update(range(low, high + 1))
    return sorted(numbers)


def add_elements(document: dict, donor: dict, elements: list[int]) -> None:
    """Copy ``elements`` from ``donor`` into ``document``, in place.

    Raises AddError, with ``document`` untouched, if it already has one of
    them or the donor lacks one.
    """
    present = [z for z in elements if str(z) in document["elements"]]
    if present:
        raise AddError(f"the document already defines Z = {present}")
    missing = [z for z in elements if str(z) not in donor["elements"]]
    if missing:
        raise AddError(f"the donor does not define Z = {missing}")

    merged = dict(document["elements"])
    function_types = set(document.get("function_types", []))
    for z in elements:
        entry = copy.deepcopy(donor["elements"][str(z)])
        merged[str(z)] = entry
        for shell in entry.get("electron_shells", []):
            if "function_type" in shell:
                function_types.add(shell["function_type"])
    document["elements"] = {key: merged[key] for key in sorted(merged, key=int)}
    if "function_types" in document:
        document["function_types"] = sorted(function_types)

    listed = ", ".join(str(z) for z in elements)
    note = (
        f"Z = {listed} taken from {donor.get('name', 'the donor set')} "
        "by tools/basis/add_elements.py"
    )
    previous = document.get("revision_description", "")
    document["revision_description"] = f"{previous}; {note}" if previous else note


def _load(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or "elements" not in document:
        raise AddError("no 'elements' block")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="add_elements.py",
        description="Give a BSE JSON basis set elements from another one, in place.",
    )
    parser.add_argument("input", type=Path, metavar="FILE", help="BSE JSON document")
    parser.add_argument(
        "--from",
        dest="donor",
        type=Path,
        required=True,
        metavar="DONOR",
        help="the BSE JSON document the elements are copied from",
    )
    parser.add_argument(
        "--elements",
        required=True,
        metavar="Z",
        help="atomic numbers to copy: a comma list of numbers and ranges (1,2 or 1-2)",
    )
    args = parser.parse_args(argv)

    documents = []
    for path in (args.input, args.donor):
        try:
            documents.append(_load(path))
        except (OSError, json.JSONDecodeError, AddError) as exc:
            print(f"error: {path}: {exc}", file=sys.stderr)
            return 1
    document, donor = documents

    try:
        elements = parse_elements(args.elements)
        add_elements(document, donor, elements)
    except AddError as exc:
        print(f"error: {args.input}: {exc}", file=sys.stderr)
        return 1

    tmp = args.input.with_suffix(args.input.suffix + ".tmp")
    tmp.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.input)
    print(f"wrote {args.input} ({len(elements)} elements from {args.donor})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
