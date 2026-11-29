#!/usr/bin/env python3
"""Find, check and select Turbospectrum line lists by wavelength.

Line-list files cover different wavelength ranges (the 2026 release: GES 4750-6850
and 8500-8950 A, VALD for the rest), and a range missing from the configured files
is not an error for bsyn: those lines are silently absent from the spectra. This
module scans the files once (the result is cached), so a config can say

    "paths": {"linelist_path": "input_files/linelists", "linelist_files": "auto", "molecules": true}

and get exactly the atomic lists that cover grid.synthesis.lam_min..lam_max, plus,
with ``molecules``, the molecular lists trimmed to that window (they ship zipped,
which bsyn cannot read, and are 2.6 GB unpacked). Explicit file lists keep working;
for them the pipeline only warns about uncovered wavelengths.

Inspect a directory from the command line:

    python3 scripts/linelists.py                          # what each file covers
    python3 scripts/linelists.py --range 8400 8800        # what "auto" would pick
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# "'<species code> ' <ion> <nlines>", e.g. "'   3.000            '    1	13" or "'0106.000012 ' 1 18028".
HEADER = re.compile(r"^'\s*([\d.]+)\s*'\s+\d+\s+(\d+)\s*$")
# Lines closer than this belong to one covered interval; a wider empty stretch is a gap.
COVERAGE_GAP = 25.0
# Molecule lists are trimmed to the synthesis window plus this margin so edge line wings are kept.
DEFAULT_MARGIN = 25.0
INDEX_VERSION = 2
_SKIP_DIR_PREFIXES = ("obsolete", "convert", ".")


# ----------------------------------------------------------------------------- reading
def _member_name(path: str) -> Optional[str]:
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
    return names[0] if len(names) == 1 else None


def _open_text(path: str) -> io.TextIOBase:
    if path.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        member = _member_name(path)
        if member is None:
            raise ValueError(f"{path}: expected exactly one line list inside the zip")
        return io.TextIOWrapper(zf.open(member), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def iter_blocks(handle: Iterable[str]) -> Iterator[Tuple[str, str, List[str]]]:
    """Yield (header line, name line, data lines) for each species block of a bsyn list."""
    it = iter(handle)
    for header in it:
        if not header.strip():
            continue
        m = HEADER.match(header.rstrip("\n"))
        if not m:
            raise ValueError(f"expected a species header, got {header[:80]!r}")
        name = next(it, "")
        rows = [next(it, "") for _ in range(int(m.group(2)))]
        yield header, name, rows


def _intervals(wavelengths: np.ndarray, gap: float) -> List[List[float]]:
    if wavelengths.size == 0:
        return []
    w = np.sort(wavelengths)
    breaks = np.flatnonzero(np.diff(w) > gap)
    starts = np.concatenate([[w[0]], w[breaks + 1]])
    ends = np.concatenate([w[breaks], [w[-1]]])
    return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(starts, ends)]


def scan_file(path: str) -> Dict[str, Any]:
    """Wavelength coverage, line count and kind (atomic/molecular) of one line-list file."""
    waves: List[float] = []
    species: set = set()
    with _open_text(path) as fh:
        for header, _name, rows in iter_blocks(fh):
            code = HEADER.match(header.rstrip("\n")).group(1)
            species.add(code)
            waves.extend(float(r.split(None, 1)[0]) for r in rows if r.strip())
    arr = np.asarray(waves, dtype=float)
    molecular = bool(species) and all(float(c) >= 100 for c in species)
    return {
        "kind": "molecular" if molecular else "atomic",
        "n_lines": int(arr.size),
        "min": float(arr.min()) if arr.size else None,
        "max": float(arr.max()) if arr.size else None,
        "coverage": _intervals(arr, COVERAGE_GAP),
        "n_species": len(species),
        # bsyn computes H I lines (with Stark broadening) only from a species-1 block,
        # such as the one in DATA/Hlinedata; the atomic GES/VALD lists have none.
        "hydrogen": any(abs(float(c) - 1.0) < 1e-6 for c in species),
    }


def _candidate_files(directory: str) -> List[str]:
    out = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.strip().lower().startswith(_SKIP_DIR_PREFIXES))
        for name in sorted(files):
            if name.startswith(".") or name.lower().endswith((".md", ".pdf", ".py", ".json")) \
                    or name.lower().startswith("readme"):
                continue
            out.append(os.path.join(root, name))
    return out


def scan_directory(directory: str, cache_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Scan every line list under ``directory`` (skipping obsolete/convert folders and docs).

    Results are cached in ``cache_path`` keyed by path, size and mtime, so only new or
    changed files are read again. Files that are not bsyn line lists are left out.
    """
    directory = os.path.abspath(directory)
    cache: Dict[str, Any] = {}
    if cache_path and os.path.isfile(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if loaded.get("version") == INDEX_VERSION:
                cache = loaded.get("files", {})
        except (OSError, ValueError):
            cache = {}
    result: Dict[str, Dict[str, Any]] = {}
    changed = False
    for path in _candidate_files(directory):
        st = os.stat(path)
        key = f"{st.st_size}:{int(st.st_mtime)}"
        hit = cache.get(path)
        if hit and hit.get("key") == key:
            info = hit["info"]
        else:
            try:
                info = scan_file(path)
            except (ValueError, zipfile.BadZipFile, UnicodeDecodeError, IndexError):
                info = None  # not a line list
            cache[path] = {"key": key, "info": info}
            changed = True
        if info and info["n_lines"]:
            result[path] = info
    if cache_path and changed:
        try:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            tmp = f"{cache_path}.tmp-{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"version": INDEX_VERSION, "files": cache}, fh, indent=1, sort_keys=True)
            os.replace(tmp, cache_path)
        except OSError:
            pass  # a read-only location only costs a rescan next time
    return result


# ----------------------------------------------------------------------------- coverage
def _overlap(a: Sequence[Sequence[float]], lo: float, hi: float) -> float:
    return sum(max(0.0, min(b, hi) - max(a_, lo)) for a_, b in a)


def uncovered(intervals: Sequence[Sequence[float]], lo: float, hi: float, min_width: float = 5.0) -> List[Tuple[float, float]]:
    """Parts of [lo, hi] wider than ``min_width`` that no interval covers."""
    gaps, cur = [], lo
    for a, b in sorted(intervals):
        if b < cur:
            continue
        if a > cur:
            gaps.append((cur, min(a, hi)))
        cur = max(cur, b)
        if cur >= hi:
            break
    if cur < hi:
        gaps.append((cur, hi))
    return [(round(a, 1), round(b, 1)) for a, b in gaps if b - a > min_width]


def hydrogen_warning(selected: Sequence[str], index: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """A warning when none of the selected lists has H I lines (so no Balmer/Paschen lines)."""
    sel = {os.path.abspath(p) for p in selected}
    if any(index.get(p, {}).get("hydrogen") for p in sel):
        return None
    return ("no hydrogen lines in the configured line lists (Balmer, Paschen, ... will be missing); "
            "add DATA/Hlinedata or use \"linelist_files\": \"auto\"")


def coverage_warnings(selected: Sequence[str], index: Dict[str, Dict[str, Any]], lo: float, hi: float) -> List[str]:
    """Human-readable warnings for wavelengths in [lo, hi] without atomic lines."""
    sel = {os.path.abspath(p) for p in selected}
    covered = [iv for p, info in index.items() if p in sel and info["kind"] == "atomic" for iv in info["coverage"]]
    messages = []
    for a, b in uncovered(covered, lo, hi):
        fixes = [os.path.basename(p) for p, info in index.items()
                 if info["kind"] == "atomic" and p not in sel and _overlap(info["coverage"], a, b) > 0]
        hint = f"; {', '.join(fixes)} cover(s) it" if fixes else "; no available atomic list covers it"
        messages.append(f"no atomic lines at {a:g}-{b:g} A in the configured line lists{hint}")
    return messages


# ----------------------------------------------------------------------------- selection
def select_auto(index: Dict[str, Dict[str, Any]], lo: float, hi: float, *, molecules: Any = False) -> Dict[str, List[str]]:
    """Atomic files overlapping [lo, hi], and molecular files when ``molecules`` asks for them.

    ``molecules`` is False, True (every molecular list overlapping the range) or a list
    of name fragments (e.g. ["CH", "CN", "TiO"]) matched case-insensitively against
    file names. Raises ValueError when two atomic lists cover the same wavelengths
    (e.g. an old and a new release side by side), since using both doubles those lines.
    """
    atomic = sorted(p for p, i in index.items() if i["kind"] == "atomic" and _overlap(i["coverage"], lo, hi) > 0)
    for i, p in enumerate(atomic):
        for q in atomic[i + 1:]:
            shared = sum(_overlap(index[q]["coverage"], max(a, lo), min(b, hi)) for a, b in index[p]["coverage"])
            if shared > 1.0:
                raise ValueError(
                    f"line lists {os.path.basename(p)} and {os.path.basename(q)} both cover part of "
                    f"{lo:g}-{hi:g} A; list the files explicitly in linelist_files (or move the one you "
                    "do not want into an 'obsolete' subfolder)"
                )
    mol: List[str] = []
    if molecules:
        frags = None if molecules is True else [str(m).lower() for m in molecules]
        for p, info in sorted(index.items()):
            if info["kind"] != "molecular" or _overlap(info["coverage"], lo, hi) <= 0:
                continue
            name = os.path.basename(p).lower()
            if frags is None or any(f in name for f in frags):
                mol.append(p)
    return {"atomic": atomic, "molecular": mol}


def trimmed_copy(src: str, cache_dir: str, lo: float, hi: float) -> Optional[str]:
    """``src`` (plain or zipped) cut to lo..hi, cached; None when no line falls inside."""
    st = os.stat(src)
    tag = hashlib.sha256(f"{os.path.abspath(src)}|{st.st_size}|{int(st.st_mtime)}|{lo:g}|{hi:g}".encode()).hexdigest()[:12]
    stem = os.path.basename(src)
    for ext in (".zip",):
        stem = stem[: -len(ext)] if stem.endswith(ext) else stem
    dst = os.path.join(cache_dir, f"{lo:g}-{hi:g}A", f"{tag}_{stem}")
    empty_marker = dst + ".empty"
    if os.path.isfile(dst):
        return dst
    if os.path.isfile(empty_marker):
        return None
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp-{os.getpid()}"
    kept_total = 0
    with _open_text(src) as fin, open(tmp, "w", encoding="utf-8") as fout:
        for header, name, rows in iter_blocks(fin):
            kept = [r for r in rows if r.strip() and lo <= float(r.split(None, 1)[0]) <= hi]
            if not kept:
                continue
            m = HEADER.match(header.rstrip("\n"))
            fout.write(header[: m.start(2)] + str(len(kept)) + header[m.end(2):].rstrip("\n") + "\n")
            fout.write(name if name.endswith("\n") else name + "\n")
            fout.writelines(r if r.endswith("\n") else r + "\n" for r in kept)
            kept_total += len(kept)
    if kept_total:
        os.replace(tmp, dst)
        return dst
    os.remove(tmp)  # an empty list is not a valid bsyn input
    open(empty_marker, "w").close()
    return None


def cache_dir_for(linelist_dir: str, fallback: str) -> str:
    """``<linelist_dir>/.cache`` when writable (shared by every run), else ``fallback``."""
    shared = os.path.join(os.path.abspath(linelist_dir), ".cache")
    try:
        os.makedirs(shared, exist_ok=True)
        probe = os.path.join(shared, f".probe-{os.getpid()}")
        open(probe, "w").close()
        os.remove(probe)
        return shared
    except OSError:
        return fallback


def resolve_auto(
    linelist_dir: str,
    lo: float,
    hi: float,
    *,
    molecules: Any = False,
    cache_dir: str,
    margin: float = DEFAULT_MARGIN,
    hydrogen: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """(absolute files for bsyn, notes) for ``linelist_files: "auto"``.

    ``cache_dir`` holds the scan index and the trimmed molecular lists; pass
    :func:`cache_dir_for` to share it between runs. ``hydrogen`` is the path of a
    hydrogen line list (normally ``DATA/Hlinedata``) to add unless a selected
    atomic list already has H I lines; None leaves hydrogen out.
    """
    index = scan_directory(linelist_dir, os.path.join(cache_dir, "index.json"))
    if not index:
        raise FileNotFoundError(f"no Turbospectrum line lists found under {linelist_dir} "
                                "(./scripts/download_data.sh --linelists)")
    chosen = select_auto(index, lo - margin, hi + margin, molecules=molecules)
    if not chosen["atomic"]:
        raise FileNotFoundError(f"no atomic line list under {linelist_dir} covers {lo:g}-{hi:g} A")
    files = list(chosen["atomic"])
    notes = [f"atomic: {os.path.basename(p)}" for p in chosen["atomic"]]
    if hydrogen and not any(index[p].get("hydrogen") for p in chosen["atomic"]):
        if not os.path.isfile(hydrogen):
            raise FileNotFoundError(f"hydrogen line list not found: {hydrogen}")
        files.append(os.path.abspath(hydrogen))
        notes.append(f"hydrogen: {os.path.basename(hydrogen)}")
    if molecules and not chosen["molecular"]:
        notes.append(f"molecules requested but no molecular list covers {lo:g}-{hi:g} A")
    for src in chosen["molecular"]:
        out = trimmed_copy(src, cache_dir, lo - margin, hi + margin)
        if out:
            files.append(out)
    if chosen["molecular"]:
        notes.append(f"molecular: {len(chosen['molecular'])} list(s), trimmed to {lo - margin:g}-{hi + margin:g} A")
    notes.extend(coverage_warnings(chosen["atomic"], index, lo, hi))
    return files, notes


def is_auto(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "auto"
    return isinstance(value, (list, tuple)) and len(value) == 1 and is_auto(value[0])


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?", default=os.path.join(repo, "input_files", "linelists"))
    ap.add_argument("--range", nargs=2, type=float, metavar=("LAM_MIN", "LAM_MAX"),
                    help="Show what linelist_files: \"auto\" would select for this window")
    ap.add_argument("--molecules", action="store_true", help="With --range: include molecular lists")
    args = ap.parse_args(argv)

    cache = cache_dir_for(args.directory, os.path.join(repo, "runs", ".linelist_cache"))
    index = scan_directory(args.directory, os.path.join(cache, "index.json"))
    if not index:
        print(f"no line lists found under {args.directory}", file=sys.stderr)
        return 1
    print(f"{'file':58s} {'kind':9s} {'lines':>9s}  coverage [A]")
    for path, info in sorted(index.items(), key=lambda kv: (kv[1]["kind"], kv[1]["min"])):
        cov = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in info["coverage"][:4])
        if len(info["coverage"]) > 4:
            cov += f", ... ({len(info['coverage'])} intervals)"
        print(f"{os.path.relpath(path, args.directory):58s} {info['kind']:9s} {info['n_lines']:9d}  {cov}")
    if args.range:
        lo, hi = args.range
        chosen = select_auto(index, lo - DEFAULT_MARGIN, hi + DEFAULT_MARGIN, molecules=args.molecules)
        print(f"\n\"auto\" for {lo:g}-{hi:g} A would use:")
        for p in chosen["atomic"]:
            print("  ", os.path.relpath(p, args.directory))
        if not any(index[p].get("hydrogen") for p in chosen["atomic"]):
            print("   DATA/Hlinedata  (hydrogen lines, added by default; \"hydrogen\": false to leave out)")
        for p in chosen["molecular"]:
            print("  ", os.path.relpath(p, args.directory), " (trimmed to the window)")
        for msg in coverage_warnings(chosen["atomic"], index, lo, hi):
            print("WARNING:", msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
