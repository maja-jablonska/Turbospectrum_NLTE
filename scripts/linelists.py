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
INDEX_VERSION = 3
_SKIP_DIR_PREFIXES = ("obsolete", "convert", ".")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
        # Lines per 1 A bin from int(min): enough to count lines in any window without rereading.
        "hist_start": int(np.floor(arr.min())) if arr.size else 0,
        "hist": np.bincount((arr - np.floor(arr.min())).astype(int)).tolist() if arr.size else [],
    }


def lines_between(info: Dict[str, Any], lo: float, hi: float) -> int:
    """Number of lines of a scanned file with lo <= lambda < hi (1 A bins; edge bins prorated)."""
    hist, start = info.get("hist") or [], info.get("hist_start", 0)
    total = 0.0
    for k in range(max(0, int(np.floor(lo)) - start), min(len(hist), int(np.ceil(hi)) - start)):
        a, b = start + k, start + k + 1
        total += hist[k] * max(0.0, min(b, hi) - max(a, lo))
    return int(round(total))


def skipped_folders(directory: str) -> List[str]:
    """Sub-folders that scans ignore (obsolete releases, conversion tools)."""
    out = []
    for root, dirs, _files in os.walk(directory):
        for d in sorted(dirs):
            if d.strip().lower().startswith(_SKIP_DIR_PREFIXES) and not d.startswith("."):
                out.append(os.path.relpath(os.path.join(root, d), directory))
        dirs[:] = [d for d in dirs if not d.strip().lower().startswith(_SKIP_DIR_PREFIXES)]
    return out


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


def _cov_text(info: Dict[str, Any]) -> str:
    cov = info.get("coverage") or []
    text = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in cov[:3])
    return text + (f", +{len(cov) - 3} more" if len(cov) > 3 else "")


def plan_linelists(
    linelist_dir: str,
    lo: float,
    hi: float,
    *,
    cache_dir: str,
    explicit: Optional[Sequence[str]] = None,
    molecules: Any = False,
    hydrogen: Any = None,
    margin: float = DEFAULT_MARGIN,
) -> Tuple[List[str], Dict[str, Any]]:
    """Decide which line lists bsyn reads for the window lo..hi, and explain every decision.

    ``explicit`` is the resolved ``linelist_files`` list (absolute paths), or None for
    ``"auto"``. ``hydrogen``: a path to add (auto only), False for "deliberately off"
    (no warning), or None (not added; warn if no used list has H I lines). Returns ``(files handed to bsyn, report)``. The report lists every
    line list found under ``linelist_dir`` (and every explicit file), whether it is
    used, why, what it covers and how many lines it has in the window, plus warnings.
    Format it with :func:`format_report`.
    """
    linelist_dir = os.path.abspath(linelist_dir)
    index = scan_directory(linelist_dir, os.path.join(cache_dir, "index.json"))
    auto = explicit is None
    if auto and not index:
        raise FileNotFoundError(f"no Turbospectrum line lists found under {linelist_dir} "
                                "(./scripts/download_data.sh --linelists)")
    sel_lo, sel_hi = lo - margin, hi + margin
    warnings: List[str] = []
    rows: Dict[str, Dict[str, Any]] = {}

    def row(path: str, info: Dict[str, Any], used: bool, reason: str, bsyn_path: Optional[str] = None) -> None:
        kind = "hydrogen" if info.get("hydrogen") and info.get("n_species") == 1 else info["kind"]
        rel = os.path.relpath(path, linelist_dir)
        if rel.startswith(".."):  # e.g. DATA/Hlinedata: show it relative to the repository
            repo_rel = os.path.relpath(path, _REPO_ROOT)
            rel = repo_rel if not repo_rel.startswith("..") else path
        covers = f"{info['min']:.0f}-{info['max']:.0f}" if kind == "hydrogen" else _cov_text(info)
        rows[path] = {
            "file": rel,
            "path": path, "kind": kind, "used": used, "reason": reason,
            "covers": covers, "lines_total": info["n_lines"],
            "lines_in_window": lines_between(info, lo, hi),
            "bsyn_reads": bsyn_path if used else None,
        }

    if auto:
        chosen = select_auto(index, sel_lo, sel_hi, molecules=molecules)
        if not chosen["atomic"]:
            raise FileNotFoundError(f"no atomic line list under {linelist_dir} covers {lo:g}-{hi:g} A")
        files = list(chosen["atomic"])
        for p in chosen["atomic"]:
            n_in, n_sel = lines_between(index[p], lo, hi), lines_between(index[p], sel_lo, sel_hi)
            reason = ("atomic lines in the window" if n_in else
                      f"none in the window, {n_sel:,} in the margin (wings of lines just outside)")
            row(p, index[p], True, reason, p)
        h_used = any(index[p].get("hydrogen") for p in chosen["atomic"])
        if hydrogen and not h_used:
            if not os.path.isfile(hydrogen):
                raise FileNotFoundError(f"hydrogen line list not found: {hydrogen}")
            hpath = os.path.abspath(hydrogen)
            files.append(hpath)
            row(hpath, scan_file(hpath), True, "H I lines (Balmer, Paschen, ...); no atomic list has them", hpath)
            h_used = True
        for src in chosen["molecular"]:
            out = trimmed_copy(src, cache_dir, sel_lo, sel_hi)
            if out:
                files.append(out)
                row(src, index[src], True, f"molecules on; bsyn reads a copy cut to {sel_lo:g}-{sel_hi:g} A", out)
        frags = None if molecules in (True, False, None) else [str(m).lower() for m in molecules]
        for p, info in index.items():
            if p in rows:
                continue
            inside = _overlap(info["coverage"], sel_lo, sel_hi) > 0
            if info["kind"] == "molecular":
                if not molecules:
                    reason = 'molecules are off ("molecules": true adds them)'
                elif not inside:
                    reason = "no lines in the window"
                elif frags is not None:
                    reason = f"not in \"molecules\": {list(molecules)}"
                else:
                    reason = "no lines in the window"
            else:
                reason = "no lines in the window" if not inside else "not selected"
            row(p, info, False, reason)
        if molecules and not chosen["molecular"]:
            warnings.append(f"molecules requested but no molecular list has lines in {sel_lo:g}-{sel_hi:g} A")
    else:
        files = list(explicit)
        for p in files:
            info = index.get(p)
            if info is None and os.path.isfile(p):
                try:
                    info = scan_file(p)
                except (ValueError, zipfile.BadZipFile, UnicodeDecodeError, IndexError):
                    info = None
            if info is None:
                rows[p] = {"file": p, "path": p, "kind": "?", "used": True, "reason": "listed in linelist_files (not a readable line list)",
                           "covers": "", "lines_total": 0, "lines_in_window": 0, "bsyn_reads": p}
                warnings.append(f"{os.path.basename(p)} could not be read as a line list")
                continue
            if p.endswith(".zip"):
                warnings.append(f"{os.path.basename(p)} is zipped; bsyn cannot read it (use \"molecules\" with \"auto\")")
            row(p, info, True, "listed in linelist_files", p)
            index.setdefault(p, info)
        for p, info in index.items():
            if p in rows:
                continue
            inside = _overlap(info["coverage"], sel_lo, sel_hi) > 0
            row(p, info, False, "not in linelist_files; has lines in the window" if inside else "not in linelist_files")
        h_used = any(index.get(p, {}).get("hydrogen") for p in files)

    used_atomic = [p for p in files if p in index and index[p]["kind"] == "atomic"]
    warnings.extend(coverage_warnings(used_atomic, index, lo, hi))
    if not h_used and hydrogen is not False:
        warnings.append(hydrogen_warning(files, index) or "")
    report = {
        "window": [lo, hi], "margin": margin, "selection_window": [sel_lo, sel_hi],
        "mode": "auto" if auto else "explicit", "linelist_path": linelist_dir,
        "settings": {"molecules": molecules, "hydrogen": hydrogen if hydrogen else False},
        "files": sorted(rows.values(), key=lambda r: (not r["used"], r["kind"], r["file"])),
        "bsyn_reads": [rows[p]["bsyn_reads"] for p in rows if rows[p]["used"]],
        "skipped_folders": skipped_folders(linelist_dir) if os.path.isdir(linelist_dir) else [],
        "warnings": [w for w in warnings if w],
    }
    return files, report


def format_report(report: Dict[str, Any], *, collapse_unused_molecules: bool = True) -> List[str]:
    """Human-readable lines for a :func:`plan_linelists` report."""
    lo, hi = report["window"]
    slo, shi = report["selection_window"]
    mode = '"auto"' if report["mode"] == "auto" else "an explicit list"
    out = [f"Line lists for {lo:g}-{hi:g} A, from linelist_files = {mode}",
           f"  folder: {report['linelist_path']}",
           f"  files are chosen on {slo:g}-{shi:g} A (the window +/- {report['margin']:g} A margin for line wings)",
           f"  {'used':4s}  {'kind':9s}  {'lines in ' + format(lo, 'g') + '-' + format(hi, 'g'):>18s}  {'file':52s}  {'covers [A]':26s}  why"]
    unused_mol = [r for r in report["files"] if not r["used"] and r["kind"] == "molecular"]
    for r in report["files"]:
        if collapse_unused_molecules and len(unused_mol) > 3 and r in unused_mol:
            continue
        out.append(f"  {'YES' if r['used'] else 'no':4s}  {r['kind']:9s}  {r['lines_in_window']:18,d}  "
                   f"{r['file'][:52]:52s}  {r['covers'][:26]:26s}  {r['reason']}")
    if collapse_unused_molecules and len(unused_mol) > 3:
        base = sorted({r["reason"].replace("; has lines in the window", "") for r in unused_mol})
        with_lines = sum(1 for r in unused_mol if r["lines_in_window"])
        reasons = base + ([f"{with_lines} of them have lines in the window"] if with_lines else [])
        folders = sorted({os.path.dirname(r["file"]) or "." for r in unused_mol})
        out.append(f"  {'no':4s}  {'molecular':9s}  {sum(r['lines_in_window'] for r in unused_mol):18,d}  "
                   f"{(str(len(unused_mol)) + ' lists in ' + ', '.join(folders))[:52]:52s}  {'':26s}  {'; '.join(reasons)}")
    if report["skipped_folders"]:
        out.append(f"  folders not scanned: {', '.join(report['skipped_folders'])}")
    n = len(report["bsyn_reads"])
    out.append(f"  -> bsyn reads {n} file{'s' if n != 1 else ''}"
               f" ({sum(r['lines_in_window'] for r in report['files'] if r['used']):,} lines in the window)")
    for w in report["warnings"]:
        out.append(f"  WARNING: {w}")
    return out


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
    """(absolute files for bsyn, report lines) for ``linelist_files: "auto"``; see :func:`plan_linelists`."""
    files, report = plan_linelists(linelist_dir, lo, hi, cache_dir=cache_dir, molecules=molecules,
                                   hydrogen=hydrogen, margin=margin)
    return files, format_report(report)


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
    ap.add_argument("--no-hydrogen", action="store_true", help="With --range: leave out DATA/Hlinedata")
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
        _files, report = plan_linelists(
            args.directory, lo, hi, cache_dir=cache, molecules=args.molecules,
            hydrogen=None if args.no_hydrogen else os.path.join(repo, "DATA", "Hlinedata"))
        print()
        print("\n".join(format_report(report, collapse_unused_molecules=not args.molecules)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
