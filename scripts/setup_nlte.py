#!/usr/bin/env python3
"""Set up NLTE inputs for one or more elements, for a parameter box.

For each element this runs ``fetch_nlte_departures.py``: it fetches departure
coefficients for only the MARCS models in your Teff / logg / [Fe/H] box, downloads
the element's model atom, and writes a species map with that element in NLTE.
At the end it prints the config snippets to paste.

    # Fe and Mg for FGK dwarfs; streams from the public Keeper share
    python3 scripts/setup_nlte.py Fe Mg --teff 4500:6500 --logg 3.5:5 --feh=-2:0.5 --turb 02

    # check the selection and stream sizes first
    python3 scripts/setup_nlte.py Fe Mg --teff 4500:6500 --logg 3.5:5 --feh=-2:0.5 --dry-run

    # use whole grids already downloaded with  ./scripts/download_data.sh --nlte-atoms Fe Mg
    python3 scripts/setup_nlte.py Fe Mg --grid-dir input_files/nlte_data/departure_grids --teff ...

Without a box (no --teff/--logg/--feh) every model in the element's grid is
exported: 15 000+ files and several GB per element. One element is treated in
NLTE per pipeline run (the ASCII workflow overrides a single species), so each
element gets its own departure directory and species map.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fetch_nlte_departures as fetch  # noqa: E402

_BOX_FLAGS = ("--teff", "--logg", "--feh", "--turb", "--geometry")


def local_grid_files(grid_dir: str, element: str) -> Optional[Tuple[str, str]]:
    """(grid, aux) for ``element``'s MARCS grid under ``grid_dir/<El>/``, or None.

    Accepts the layout written by ``download_data.sh --nlte-atoms`` and either a
    zipped or an unpacked grid (the unpacked .bin is preferred: it is read with seeks).
    """
    folder = os.path.join(grid_dir, element)
    if not os.path.isdir(folder):
        return None
    names = [n for n in os.listdir(folder) if "stagger" not in n.lower()]  # 3D files may say "_marcs_names"
    grids = sorted(n for n in names if n.lower().startswith("nltegrid") and "_marcs_" in n.lower()
                   and n.lower().endswith((".bin", ".bin.zip")))
    auxes = sorted(n for n in names if n.lower().startswith("auxdata") and "_marcs_" in n.lower())
    if not grids or not auxes:
        return None
    grids.sort(key=lambda n: n.lower().endswith(".zip"))
    return os.path.join(folder, grids[0]), os.path.join(folder, auxes[0])


def fetch_argv(element: str, box: Sequence[str], *, grid_dir: Optional[str], dry_run: bool,
               overwrite: bool) -> List[str]:
    argv = [element, *box]
    if grid_dir:
        local = local_grid_files(grid_dir, element)
        if local is None:
            raise FileNotFoundError(
                f"no {element} MARCS grid + aux under {os.path.join(grid_dir, element)} "
                f"(download it with ./scripts/download_data.sh --nlte-atoms {element}, or drop --grid-dir)"
            )
        argv += ["--grid", local[0], "--aux", local[1]]
    if dry_run:
        argv.append("--dry-run")
    if overwrite:
        argv.append("--overwrite")
    return argv


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elements", nargs="+", metavar="EL", help="Element symbols, e.g. Fe Mg Ca")
    ap.add_argument("--teff", help="Teff [K]: MIN:MAX or a comma list (passed to fetch_nlte_departures.py)")
    ap.add_argument("--logg", help="log g: MIN:MAX or a comma list")
    ap.add_argument("--feh", help="[Fe/H]: MIN:MAX or a comma list (write --feh=-2:0.5 for negative values)")
    ap.add_argument("--turb", help="MARCS microturbulence labels, e.g. 01,02")
    ap.add_argument("--geometry", help="p, s or p,s")
    ap.add_argument("--grid-dir", help="Read grids already downloaded here (<dir>/<El>/) instead of streaming")
    ap.add_argument("--dry-run", action="store_true", help="Show the selection for each element; write nothing")
    ap.add_argument("--overwrite", action="store_true", help="Rewrite departure files that already exist")
    raw = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(raw) - 1):  # same negative-range fix as fetch_nlte_departures.py
        if raw[i] in ("--teff", "--logg", "--feh") and raw[i + 1][:1] == "-" and raw[i + 1][1:2].isdigit():
            raw[i], raw[i + 1] = f"{raw[i]}={raw[i + 1]}", ""
    args = ap.parse_args([a for a in raw if a != ""])

    box: List[str] = []
    for flag in _BOX_FLAGS:
        value = getattr(args, flag[2:])
        if value:
            box.append(f"{flag}={value}")
    if not any(f.startswith(("--teff", "--logg", "--feh")) for f in box):
        print("note: no --teff/--logg/--feh box given, so every model in each grid is exported "
              "(several GB per element).", file=sys.stderr)

    failed = []
    for element in args.elements:
        print(f"\n=== {element} ===")
        try:
            rc = fetch.main(fetch_argv(element, box, grid_dir=args.grid_dir,
                                       dry_run=args.dry_run, overwrite=args.overwrite))
        except Exception as exc:  # noqa: BLE001 - report per element, carry on with the rest
            print(f"{element}: {exc}", file=sys.stderr)
            rc = 1
        if rc:
            failed.append(element)
    if failed:
        print(f"\nFailed: {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
