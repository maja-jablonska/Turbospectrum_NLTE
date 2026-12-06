#!/usr/bin/env python3
"""Fetch NLTE departure coefficients for only the MARCS models you need.

The published NLTE departure grids are single binary files of 2-30 GB per element
(e.g. ``NLTEgrid4TS_Fe_MARCS_May-07-2021.bin``, 1.7 GB zipped / 4.2 GB unpacked).
A grid of synthetic spectra usually needs a few dozen to a few thousand of the
~15 000 atmosphere models in it. This script:

1. selects models from the grid's auxiliary index (``auxData_<El>_MARCS_*.dat``) by a
   Teff / logg / [Fe/H] box (and optionally microturbulence label and geometry);
2. streams the grid once, decompressing the ``.bin.zip`` on the fly when it is remote
   or zipped, and stops as soon as the last selected record has been read;
3. writes one ASCII departure file per model, in the format and naming that the
   pipeline's ASCII workflow reads (``nlte_ascii_departures`` in a pipeline config);
4. downloads the element's model atom (unless it is already present) and writes a
   species map (``SPECIES_LTE_NLTE_<El>.dat``) with that element set to NLTE, so a
   config for any element needs only the two snippets printed at the end.

Nothing larger than one record (~0.3 MB for Fe) is held in memory or written to disk.

Examples::

    # Fe departures for FGK dwarfs and subgiants, straight from the public Keeper share
    python scripts/fetch_nlte_departures.py Fe --teff 4500:6500 --logg 3.5:5.0 --feh -1.5:0.5

    # see what would be fetched and how much of the grid must be streamed
    python scripts/fetch_nlte_departures.py Fe --teff 5000:6000 --logg 4:5 --feh -1:0 --dry-run

    # use a grid you already have (plain .bin is read with seeks, no streaming needed)
    python scripts/fetch_nlte_departures.py Fe --grid /data/NLTEgrid4TS_Fe_MARCS_May-07-2021.bin \\
        --aux /data/auxData_Fe_MARCS_May-07-2021.dat --teff 4500:6500 --logg 3.5:5 --feh -2:0.5

Then point a pipeline config at the output directory and the species map (the
script prints both snippets with the paths filled in)::

    "nlte_ascii_departures": {"directory": "input_files/nlte_data/ascii/Mg", "species": "Mg",
                              "abundance_column": "feh", "abundance_scale": "relative", "match": "nearest"}
    "turbospectrum": {"overrides": {"nlte": {"enabled": true,
        "nlte_info_file": "input_files/nlte_data/species_maps/SPECIES_LTE_NLTE_Mg.dat"}}}

For several elements in NLTE in one run, list one nlte_ascii_departures entry per element
(README, NLTE Quickstart); an entry's model_atom can point at the atom this script downloads.

A rerun skips models whose file already exists, so an interrupted fetch can simply be
restarted (the stream restarts from the beginning of the grid).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import urllib.parse
import urllib.request
import zlib
from typing import BinaryIO, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from export_nlte_grid_ascii import ModelListEntry, parse_nlte_model_list  # noqa: E402
from read_nlte_grid import _MAX_NDEP, _MAX_NLEV, write_departures_for_ts  # noqa: E402

REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
KEEPER_SHARE = "6eaecbf95b88448f98a4"
KEEPER_API = f"https://keeper.mpdl.mpg.de/api/v2.1/share-links/{KEEPER_SHARE}/dirents/"
KEEPER_DL = f"https://keeper.mpdl.mpg.de/d/{KEEPER_SHARE}/files/"
USER_AGENT = "turbospectrum-nlte-fetch"
CHUNK = 1 << 20
_TURB_RE = re.compile(r"_t(\d\d)_")


# ----------------------------------------------------------------------------- selection
def parse_range(text: Optional[str]):
    """'4500:6500' -> (4500.0, 6500.0) inclusive range; '5000,5500' -> exact values {5000.0, 5500.0};
    a single number selects that value."""
    if text is None:
        return None
    if "," in str(text):
        return frozenset(float(v) for v in str(text).split(",") if v.strip())
    parts = [p for p in str(text).split(":")]
    if len(parts) == 1:
        value = float(parts[0])
        return value, value
    if len(parts) != 2:
        raise ValueError(f"expected MIN:MAX, got {text!r}")
    lo, hi = float(parts[0]), float(parts[1])
    return (lo, hi) if lo <= hi else (hi, lo)


def select_models(
    entries: Sequence[ModelListEntry],
    *,
    teff=None,
    logg=None,
    feh=None,
    turb: Optional[Sequence[str]] = None,
    geometry: Optional[Sequence[str]] = None,
) -> List[ModelListEntry]:
    """Entries matching every criterion, sorted by byte pointer. Each of teff/logg/feh is None (any),
    a (min, max) inclusive range, or a set of exact values."""
    eps = 1e-6

    def inside(value: float, box) -> bool:
        if box is None:
            return True
        if isinstance(box, (set, frozenset)):
            return any(abs(value - v) <= eps for v in box)
        return box[0] - eps <= value <= box[1] + eps

    turbs = {f"{int(t):02d}" for t in turb} if turb else None
    geoms = {g.lower()[0] for g in geometry} if geometry else None
    out = []
    for e in entries:
        if not (inside(e.teff, teff) and inside(e.logg, logg) and inside(e.metal, feh)):
            continue
        if turbs is not None:
            m = _TURB_RE.search(e.id_model)
            if not m or m.group(1) not in turbs:
                continue
        if geoms is not None and e.id_model[:1].lower() not in geoms:
            continue
        out.append(e)
    return sorted(out, key=lambda e: e.pointer)


def read_records_file(path: str) -> List[Tuple[str, Optional[float]]]:
    """Parse a --records file: one ``<model id> [A(X)]`` per line; ``#`` starts a comment.

    Without an abundance every abundance of that model is kept."""
    records: List[Tuple[str, Optional[float]]] = []
    with open(path) as fh:
        for line in fh:
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            if len(parts) > 2:
                raise ValueError(f"{path}: expected '<model id> [A(X)]', got {line.strip()!r}")
            records.append((parts[0].strip("'"), float(parts[1]) if len(parts) == 2 else None))
    return records


def filter_records(
    entries: Sequence[ModelListEntry], records: Sequence[Tuple[str, Optional[float]]]
) -> List[ModelListEntry]:
    """Keep the entries named in ``records`` (all abundances of a model listed without one).

    Raises ValueError for a listed model or (model, abundance) the index does not have, so a typo
    cannot silently shrink the selection."""
    whole = {m for m, a in records if a is None}
    pairs = {(m, round(a, 3)) for m, a in records if a is not None}
    out = [e for e in entries if e.id_model in whole or (e.id_model, round(e.abundance, 3)) in pairs]
    found_models = {e.id_model for e in out}
    found_pairs = {(e.id_model, round(e.abundance, 3)) for e in out}
    missing = sorted(whole - found_models) + [f"{m} A={a:+.3f}" for m, a in sorted(pairs - found_pairs)]
    if missing:
        raise ValueError(f"{len(missing)} record(s) not in the aux index, e.g. {missing[:3]}")
    return sorted(out, key=lambda e: e.pointer)


def output_name(entry: ModelListEntry) -> str:
    """<aux line>_<model id>_abu<A(X)>.dat, matched by scripts/nlte_ascii_departures.py."""
    return f"{entry.line_index:06d}_{entry.id_model}_abu{entry.abundance:+.3f}.dat"


# ----------------------------------------------------------------------------- byte sources
def _open_url(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def _raw_chunks(source: str) -> Iterator[bytes]:
    if re.match(r"^(https?|file)://", source):
        with _open_url(source) as resp:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    return
                yield chunk
    else:
        with open(source, "rb") as fh:
            while True:
                chunk = fh.read(CHUNK)
                if not chunk:
                    return
                yield chunk


class ByteStream:
    """Forward-only reader over an iterator of byte chunks, tracking the absolute offset."""

    def __init__(self, chunks: Iterable[bytes]):
        self._it = iter(chunks)
        self._buf = bytearray()
        self.offset = 0  # absolute offset of self._buf[0]
        self.consumed_chunks = 0

    def _more(self) -> bool:
        try:
            chunk = next(self._it)
        except StopIteration:
            return False
        self._buf += chunk
        self.consumed_chunks += 1
        return True

    def read(self, n: int) -> bytes:
        while len(self._buf) < n:
            if not self._more():
                break
        out = bytes(self._buf[:n])
        del self._buf[:n]
        self.offset += len(out)
        if len(out) < n:
            raise EOFError(f"stream ended at byte {self.offset}, needed {n - len(out)} more")
        return out

    def skip_to(self, absolute: int) -> None:
        if absolute < self.offset:
            raise ValueError(f"cannot seek backwards to {absolute} (at {self.offset})")
        while self.offset + len(self._buf) < absolute:
            self.offset += len(self._buf)
            self._buf.clear()
            if not self._more():
                raise EOFError(f"stream ended at byte {self.offset} before {absolute}")
        del self._buf[: absolute - self.offset]
        self.offset = absolute


def _unzip_chunks(raw: Iterable[bytes]) -> Iterator[bytes]:
    """Decompress the first member of a zip archive from a forward-only byte stream."""
    stream = ByteStream(raw)
    header = stream.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("not a zip archive (no local file header)")
    method = struct.unpack("<H", header[8:10])[0]
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    stream.read(name_len + extra_len)
    if method == 0:  # stored
        yield from _drain(stream)
        return
    if method != 8:
        raise ValueError(f"unsupported zip compression method {method}")
    inflater = zlib.decompressobj(-15)
    for chunk in _drain(stream):
        data = inflater.decompress(chunk)
        if data:
            yield data
        if inflater.eof:
            return
    tail = inflater.flush()
    if tail:
        yield tail


def _drain(stream: ByteStream) -> Iterator[bytes]:
    if stream._buf:
        data = bytes(stream._buf)
        stream._buf.clear()
        yield data
    for chunk in stream._it:
        yield chunk


def grid_chunks(source: str) -> Iterator[bytes]:
    """Uncompressed grid bytes from a local/remote .bin or .bin.zip (zip detected by its magic bytes)."""
    raw = _raw_chunks(source)
    first = b""
    for chunk in raw:
        first = chunk
        break

    def replay() -> Iterator[bytes]:
        if first:
            yield first
        yield from raw

    if first[:4] == b"PK\x03\x04":
        return _unzip_chunks(replay())
    return replay()


# ----------------------------------------------------------------------------- records
def read_record(stream: ByteStream) -> Tuple[str, np.ndarray, np.ndarray]:
    """Read one record at the current position: (model id, log10 tau, departures[nk, ndep])."""
    model_id = stream.read(500).decode("utf-8", "ignore").strip()
    ndep, nk = struct.unpack("<ii", stream.read(8))
    if not (1 <= ndep <= _MAX_NDEP and 1 <= nk <= _MAX_NLEV):
        raise ValueError(f"unreasonable record header ndep={ndep} nk={nk}: wrong pointer or aux file")
    tau_lin = np.frombuffer(stream.read(8 * ndep), dtype="<f8")
    depart = np.frombuffer(stream.read(8 * ndep * nk), dtype="<f8").reshape(nk, ndep)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.log10(tau_lin)
    return model_id, tau, depart


def extract(
    source: str,
    selected: Sequence[ModelListEntry],
    out_dir: str,
    *,
    skip_existing: bool = True,
    log=print,
) -> int:
    """Stream `source` once and write ASCII departures for `selected`. Returns files written."""
    os.makedirs(out_dir, exist_ok=True)
    todo = [e for e in sorted(selected, key=lambda e: e.pointer)
            if not (skip_existing and os.path.isfile(os.path.join(out_dir, output_name(e))))]
    if not todo:
        log("All selected departure files already exist.")
        return 0

    stream = ByteStream(grid_chunks(source))
    next_report = 256 << 20
    written = 0
    for entry in todo:
        stream.skip_to(entry.pointer - 1)  # aux pointers are 1-based
        model_id, tau, depart = read_record(stream)
        if model_id != entry.id_model:
            raise ValueError(f"record at byte {entry.pointer} is {model_id!r}, aux says {entry.id_model!r}")
        final = os.path.join(out_dir, output_name(entry))
        tmp = final + ".part"
        write_departures_for_ts(tmp, tau, depart, entry.abundance)
        os.replace(tmp, final)  # never leave a half-written file that a rerun would skip
        written += 1
        if stream.offset >= next_report or written == len(todo):
            log(f"  {written}/{len(todo)} models, {stream.offset / 1e9:.2f} GB of grid streamed")
            next_report = stream.offset + (256 << 20)
    return written


# ----------------------------------------------------------------------------- Keeper lookup
def keeper_listing(element: str) -> List[dict]:
    url = KEEPER_API + "?" + urllib.parse.urlencode({"path": f"/dep-grids/{element}/"})
    with _open_url(url) as resp:
        return json.load(resp).get("dirent_list", [])


def keeper_file_url(element: str, name: str) -> str:
    return KEEPER_DL + "?" + urllib.parse.urlencode({"p": f"/dep-grids/{element}/{name}", "dl": "1"})


def pick_marcs_files(listing: Sequence[dict]) -> Tuple[str, str]:
    """(grid file name, aux file name) for the MARCS (1D) grid in a Keeper element folder."""
    # The STAGGER (3D) files are excluded explicitly: some carry "_marcs_names" in their name.
    names = [d["file_name"] for d in listing if not d.get("is_dir") and "stagger" not in d["file_name"].lower()]
    grids = sorted(n for n in names if n.lower().startswith("nltegrid") and "_marcs_" in n.lower())
    auxes = sorted(n for n in names if n.lower().startswith("auxdata") and "_marcs_" in n.lower())
    if not grids or not auxes:
        raise FileNotFoundError(f"no MARCS NLTEgrid/auxData pair in listing: {names}")
    return grids[0], auxes[0]


def pick_model_atom(listing: Sequence[dict], preferred: Optional[str] = None) -> str:
    """The model atom file in a Keeper element folder.

    With several ``atom.*`` files the one ending in ``_ref`` (the reference model,
    e.g. O's ``atom.o41f_ref``) is taken; otherwise ``preferred`` must name one.
    """
    atoms = sorted(d["file_name"] for d in listing if not d.get("is_dir") and d["file_name"].startswith("atom."))
    if preferred:
        if preferred not in atoms:
            raise FileNotFoundError(f"model atom {preferred!r} not on the share; available: {atoms}")
        return preferred
    if len(atoms) == 1:
        return atoms[0]
    ref = [a for a in atoms if a.endswith("_ref")]
    if len(ref) == 1:
        return ref[0]
    raise ValueError(f"several model atoms on the share ({atoms}); choose one with --atom")


def write_species_map(path: str, *, element: str, atom_dir: str, atom_file: str,
                      departure_dir: str, departure_file: str) -> str:
    """Write a species map with ``element`` as the only NLTE species.

    The ASCII workflow replaces the departure entry per star, so ``departure_file``
    only has to exist (any of the fetched files). Other species stay LTE: a map
    that lists a second NLTE species would need a departure file for it as well.
    """
    from nlte_ascii_departures import PERIODIC_TABLE  # local: keep the module import-light

    z = PERIODIC_TABLE[element.lower()]
    text = (
        "# This file controls which species are treated in LTE/NLTE\n"
        f"# Written by scripts/fetch_nlte_departures.py: {element} in NLTE, every other species LTE.\n"
        "# each line: atomic number / name / (n)lte / model atom / departure file / binary|ascii\n"
        "#\n"
        "# path for model atom files     ! don't change this line !\n"
        f"{os.path.join(os.path.abspath(atom_dir), '')}\n"
        "#\n"
        "# path for departure files      ! don't change this line !\n"
        f"{os.path.join(os.path.abspath(departure_dir), '')}\n"
        "#\n"
        "# atomic (N)LTE setup\n"
        f"{z}\t'{element}'\t'nlte'\t'{atom_file}'\t'{departure_file}'\t'ascii'\n"
    )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return path


def config_snippet(element: str, departure_dir: str, species_map: Optional[str]) -> str:
    ascii_block = {
        "directory": departure_dir, "species": element,
        "abundance_column": "feh" if element == "Fe" else element.lower(),
        "abundance_scale": "relative", "match": "nearest",
    }
    lines = ['"nlte_ascii_departures": ' + json.dumps(ascii_block)]
    if species_map:
        lines.append('"turbospectrum": {"overrides": {"nlte": ' + json.dumps(
            {"enabled": True, "nlte_info_file": species_map}) + "}}")
    return "\n".join(lines)


def download_small(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    with _open_url(url) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element", help="Element symbol as on the Keeper share, e.g. Fe, Mg, Ca")
    ap.add_argument("--teff", help="Teff [K]: MIN:MAX (inclusive) or a comma list of grid values")
    ap.add_argument("--logg", help="log g: MIN:MAX or a comma list")
    ap.add_argument("--feh", help="[Fe/H] (the MARCS model metallicity): MIN:MAX or a comma list")
    ap.add_argument("--turb", help="Comma list of MARCS microturbulence labels to keep, e.g. 01,02 (default: all)")
    ap.add_argument("--geometry", help="Comma list: p (plane-parallel), s (spherical). Default: both")
    ap.add_argument("--grid", help="Grid source: local .bin/.bin.zip path or URL (default: Keeper share)")
    ap.add_argument("--aux", help="Auxiliary model index (default: download from Keeper next to --out)")
    ap.add_argument("--out", help="Output directory (default: input_files/nlte_data/ascii/<El>)")
    ap.add_argument("--atom", help="Model atom file name, when the share has several for the element")
    ap.add_argument("--atom-dir", help="Where the model atom goes (default: DATA/ATOM if it already holds it, "
                                       "else input_files/nlte_data/model_atoms)")
    ap.add_argument("--species-map", help="Species map to write (default: "
                                          "input_files/nlte_data/species_maps/SPECIES_LTE_NLTE_<El>.dat)")
    ap.add_argument("--no-atom", action="store_true",
                    help="Fetch departures only: no model atom download, no species map")
    ap.add_argument("--overwrite", action="store_true", help="Rewrite files that already exist")
    ap.add_argument("--dry-run", action="store_true", help="List the selection and stream size, write nothing")
    ap.add_argument("--records", help="File of '<model id> [A(X)]' lines: keep only these models (and abundances); "
                                      "applied after the box options")
    # Let "--feh -1.5:0.5" work: argparse would otherwise read "-1.5:0.5" as an option.
    raw = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(raw) - 1):
        if raw[i] in ("--teff", "--logg", "--feh") and re.match(r"^-\d", raw[i + 1]):
            raw[i], raw[i + 1] = f"{raw[i]}={raw[i + 1]}", ""
    args = ap.parse_args([a for a in raw if a != ""])

    element = args.element[:1].upper() + args.element[1:].lower()
    out_dir = os.path.abspath(args.out or os.path.join(REPO_ROOT, "input_files", "nlte_data", "ascii", element))

    grid_source, aux_path = args.grid, args.aux
    listing: Optional[List[dict]] = None
    if grid_source is None or aux_path is None:
        listing = keeper_listing(element)
        grid_name, aux_name = pick_marcs_files(listing)
        if grid_source is None:
            grid_source = keeper_file_url(element, grid_name)
            print(f"grid: {grid_name} (Keeper, streamed)")
        if aux_path is None:
            aux_path = os.path.join(os.path.dirname(out_dir), aux_name)
            if not os.path.isfile(aux_path):
                print(f"downloading index {aux_name} -> {aux_path}")
                download_small(keeper_file_url(element, aux_name), aux_path)

    entries = parse_nlte_model_list(aux_path)
    selected = select_models(
        entries,
        teff=parse_range(args.teff), logg=parse_range(args.logg), feh=parse_range(args.feh),
        turb=args.turb.split(",") if args.turb else None,
        geometry=args.geometry.split(",") if args.geometry else None,
    )
    if args.records:
        selected = filter_records(selected, read_records_file(args.records))
    if not selected:
        print("No models in the aux index match the selection.", file=sys.stderr)
        return 1
    last = selected[-1]
    print(f"selected {len(selected)} of {len(entries)} models; the stream stops after "
          f"{(last.pointer / 1e9):.2f} GB of the uncompressed grid ({last.id_model})")
    if args.dry_run:
        for e in selected[:20]:
            print("  ", output_name(e))
        if len(selected) > 20:
            print(f"   ... and {len(selected) - 20} more")
        return 0

    written = extract(grid_source, selected, out_dir, skip_existing=not args.overwrite)
    print(f"wrote {written} file(s); {len(selected)} departure files in {out_dir}")

    species_map = None
    if not args.no_atom:
        shipped = os.path.join(REPO_ROOT, "DATA", "ATOM")
        downloaded = os.path.join(REPO_ROOT, "input_files", "nlte_data", "model_atoms")
        local_dirs = [args.atom_dir] if args.atom_dir else [shipped, downloaded]
        if args.atom and any(os.path.isfile(os.path.join(d, args.atom)) for d in local_dirs):
            atom_name = args.atom  # already on disk: no need to ask the share
        else:
            atom_name = pick_model_atom(listing if listing is not None else keeper_listing(element), args.atom)
        atom_dir = os.path.abspath(next(
            (d for d in local_dirs if os.path.isfile(os.path.join(d, atom_name))), local_dirs[-1]))
        atom_path = os.path.join(atom_dir, atom_name)
        if not os.path.isfile(atom_path):
            print(f"downloading model atom {atom_name} -> {atom_path}")
            download_small(keeper_file_url(element, atom_name), atom_path)
        species_map = write_species_map(
            os.path.abspath(args.species_map or os.path.join(
                REPO_ROOT, "input_files", "nlte_data", "species_maps", f"SPECIES_LTE_NLTE_{element}.dat")),
            element=element, atom_dir=atom_dir, atom_file=atom_name,
            departure_dir=out_dir, departure_file=output_name(selected[0]),
        )
        print(f"species map ({element} NLTE, all else LTE): {species_map}")

    print("\nAdd to your pipeline config (plus grid.synthesis.calculation_mode = \"NLTE\"):")
    print(config_snippet(element, out_dir, species_map))
    if element != "Fe":
        print(f"(the grid needs a [{element}/Fe] column named \"{element.lower()}\", e.g. in grid.abundances; "
              f"departures exist only at the abundances in the index, \"match\": \"nearest\" picks the closest)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
