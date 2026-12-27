from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import re
import shlex
import shutil
from typing import Any, Dict, Mapping, Sequence

import numpy as np

NLTE_ASCII_CONTROL_KEYS = (
    "nlte_ascii_departure_dir",
    "nlte_ascii_departure_species",
    "nlte_ascii_abundance_column",
    "nlte_ascii_abundance_scale",
    "nlte_ascii_solar_abundance",
    "nlte_ascii_match",
    "nlte_ascii_model_atom",
    "nlte_ascii_abundance_tolerance",
    "nlte_ascii_bracket_abundance",
    "nlte_ascii_missing_departures",
)

# Several NLTE species per run are stored in the same per-row columns, their
# values joined with this separator in config order (one species: no separator,
# so single-species grids keep their old schema).
NLTE_ASCII_SPECIES_SEP = ";"

_ELEMENT_SYMBOLS = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
)

PERIODIC_TABLE = {symbol.lower(): atomic_number for atomic_number, symbol in enumerate(_ELEMENT_SYMBOLS) if symbol}
ATOMIC_SYMBOL_BY_NUMBER = {atomic_number: symbol for atomic_number, symbol in enumerate(_ELEMENT_SYMBOLS) if symbol}

# Default solar abundances on the usual log epsilon(H)=12 scale.
# These defaults are used when converting relative [X/Fe] values into the
# absolute abundance token encoded in NLTE ASCII departure filenames.
#
# Keep this table aligned with Turbospectrum's current hard-coded
# `ABUND_SOURCE='magg'` runtime default in `run_turbospectrum.py`, so that
# relative-abundance selectors choose files on the same solar scale BSYN uses.
DEFAULT_SOLAR_ABUNDANCE = {
    "h": 12.00,
    "he": 10.93,
    "li": 1.05,
    "be": 1.38,
    "b": 2.70,
    "c": 8.56,
    "n": 7.98,
    "o": 8.77,
    "f": 4.67,
    "ne": 8.15,
    "na": 6.33,
    "mg": 7.58,
    "al": 6.48,
    "si": 7.567,
    "p": 5.48,
    "s": 7.21,
    "cl": 5.29,
    "ar": 6.50,
    "k": 5.12,
    "ca": 6.32,
    "sc": 3.09,
    "ti": 4.96,
    "v": 4.01,
    "cr": 5.69,
    "mn": 5.53,
    "fe": 7.51,
    "co": 4.92,
    "ni": 6.25,
    "cu": 4.21,
    "zn": 4.60,
    "sr": 2.92,
    "y": 2.21,
    "zr": 2.58,
    "ba": 2.17,
    "eu": 0.52,
}

_FILENAME_RE = re.compile(
    r"^(?:(?P<prefix>\d+)_)?(?P<stem>.+?)_abu(?P<abundance>[+-]?\d+(?:\.\d+)?)\.(?P<ext>[^.]+)$",
    flags=re.IGNORECASE,
)
_RELATIVE_FLOAT_TOL = 5e-4


def _normalize_key(raw_value: Any) -> str:
    return "".join(ch for ch in str(raw_value if raw_value is not None else "").strip().lower() if ch.isalnum())


def _as_abspath(path: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(str(path))))


def _resolve_dir(path: str, base_dir: Any = None) -> str:
    """Resolve a directory path, honouring the config-relative convention.

    Relative paths are resolved against *base_dir* (the directory of the config
    file that supplied the value), matching how every other config path is
    resolved (``_abs_from(cfg_dir, ...)`` in the grid scripts). When *base_dir*
    is omitted the behaviour falls back to the historical cwd-relative
    resolution, so existing callers and absolute paths are unaffected.
    """
    expanded = os.path.expanduser(os.path.expandvars(str(path)))
    if base_dir and not os.path.isabs(expanded):
        expanded = os.path.join(str(base_dir), expanded)
    return os.path.abspath(expanded)


def _coerce_float(raw_value: Any, *, label: str) -> float:
    text = str(raw_value if raw_value is not None else "").strip()
    if not text:
        raise ValueError(f"{label} is required")
    try:
        return float(text)
    except Exception as exc:
        raise ValueError(f"{label} must be numeric, got {raw_value!r}") from exc


# bsyn.f stops when any |tau_dep / tau_model - 1| exceeds 1e-5. Stay a little
# inside that so a file we leave untouched is never rejected by the Fortran.
_BSYN_TAU_RTOL = 5e-6


def read_marcs_log_tau5(model_path: str) -> list[str]:
    """The lgTau5 column of a MARCS ``.mod`` file, as the strings written there."""
    with open(model_path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    for i, line in enumerate(lines):
        if "lgTauR" in line and "lgTau5" in line:
            col = line.split().index("lgTau5")
            out: list[str] = []
            for row in lines[i + 1:]:
                fields = row.split()
                if not fields or not fields[0].isdigit():
                    break
                out.append(fields[col])
            return out
    raise ValueError(f"no 'lgTauR lgTau5' structure table in MARCS model {model_path}")


def align_departure_tau(
    departure_path: str,
    model_path: str,
    *,
    tolerance_dex: float,
    output_root: str,
) -> tuple[str, float]:
    """Make a departure file's depth scale agree with the model atmosphere.

    Some published departure grids were computed on a slightly different
    version of the MARCS model they are labelled with: log tau5 differs by a
    few 1e-4 dex at some depths, and bsyn then stops with "tau scales differ in
    model atmos and in departure coefficient file". Within ``tolerance_dex``
    the departure coefficients are kept as they are and the depth column is
    relabelled with the model's log tau5 (written to a cached copy; the source
    file is never modified). Beyond it a ValueError explains the mismatch.

    Returns ``(path to hand to bsyn, max |delta log tau|)``. A file that already
    matches is returned unchanged. When the two cannot be compared (unreadable
    model, different depth counts) the original path is returned with NaN and
    bsyn's own check decides.
    """
    with open(departure_path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines(keepends=True)
    data_idx = [i for i, ln in enumerate(lines) if ln.strip() and not ln.lstrip().startswith(("#", "!"))]
    try:
        ndep = int(lines[data_idx[1]].split()[0])
        tau_idx = data_idx[3:3 + ndep]
        dep_log_tau = np.array([float(lines[i].split()[0]) for i in tau_idx])
        model_strings = read_marcs_log_tau5(model_path)
    except (IndexError, ValueError, OSError):
        return departure_path, float("nan")
    if len(tau_idx) != ndep or len(model_strings) != ndep:
        return departure_path, float("nan")
    model_log_tau = np.array([float(x) for x in model_strings])

    delta = np.abs(dep_log_tau - model_log_tau)
    max_delta = float(np.max(delta)) if delta.size else 0.0
    if np.all(np.abs(10.0 ** (dep_log_tau - model_log_tau) - 1.0) <= _BSYN_TAU_RTOL):
        return departure_path, max_delta
    if not max_delta <= float(tolerance_dex):
        worst = int(np.argmax(delta))
        raise ValueError(
            f"departure file {os.path.basename(departure_path)} and model atmosphere "
            f"{os.path.basename(model_path)} have different depth scales: |delta log tau5| up to "
            f"{max_delta:.2e} dex (depth {worst + 1}), above turbospectrum.nlte.tau_tolerance_dex="
            f"{float(tolerance_dex):g}. The departures were probably computed on another version of "
            "this model; raise the tolerance only if you accept that."
        )

    digest = hashlib.sha256(
        f"{_as_abspath(departure_path)}|{_as_abspath(model_path)}".encode("utf-8")
    ).hexdigest()[:16]
    target = os.path.join(_as_abspath(output_root), "nlte_tau_aligned", digest, os.path.basename(departure_path))
    if not os.path.isfile(target):
        for i, value in zip(tau_idx, model_strings):
            lines[i] = f" {value}\n"
        # No note in the file itself: bsyn reads exactly eight header lines.
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        os.replace(tmp, target)
    return target, max_delta


def read_departure_file_abundance(path: str) -> float:
    """Read the abundance stored inside a TS ASCII departure file.

    Exported per-abundance ASCII files encode the authoritative NLTE abundance
    in the first numeric line after comment headers. We use that value, rather
    than trusting the filename token alone, when wiring an override back into
    BSYN.
    """
    resolved = _as_abspath(path)
    with open(resolved, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith(("#", "!")):
                continue
            try:
                return float(line.split()[0])
            except (TypeError, ValueError):
                continue
    raise ValueError(f"Could not read abundance header from departure file: {resolved}")


def relabel_departure_abundance(path: str, abundance: float, *, output_root: str) -> str:
    """Return a copy of a departure file whose abundance line reads ``abundance``.

    bsyn stops ("Change abundance in script!") unless the departure file's
    abundance matches the star's to 1e-4 dex. When a selector's
    ``abundance_tolerance`` accepts a file computed at a slightly different
    abundance (e.g. the Fe grid on 7.50 + [Fe/H] while bsyn's solar A(Fe) is
    7.51), the departure coefficients are kept and only that line is changed,
    in a cached copy; the source file is never modified. A file that already
    matches is returned unchanged.
    """
    resolved = _as_abspath(path)
    with open(resolved, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines(keepends=True)
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped and not stripped.startswith(("#", "!")):
            break
    else:
        raise ValueError(f"Could not read abundance header from departure file: {resolved}")
    if abs(float(stripped.split()[0]) - float(abundance)) <= 1e-6:
        return resolved
    value = f"{float(abundance):.4f}"
    digest = hashlib.sha256(f"{resolved}|{value}".encode("utf-8")).hexdigest()[:16]
    target = os.path.join(_as_abspath(output_root), "nlte_abundance_relabelled", digest, os.path.basename(resolved))
    if not os.path.isfile(target):
        lines[idx] = f"{value}\n"
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        os.replace(tmp, target)
    return target


def read_departure_ascii(path: str) -> tuple[float, np.ndarray, np.ndarray]:
    """(abundance, log tau [ndep], departure coefficients [ndep, nlev]) of a TS ASCII departure file."""
    resolved = _as_abspath(path)
    tokens: list[str] = []
    with open(resolved, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            stripped = raw.strip()
            if stripped and not stripped.startswith(("#", "!")):
                tokens.extend(stripped.split())
    try:
        abundance = float(tokens[0])
        ndep, nlev = int(float(tokens[1])), int(float(tokens[2]))
        values = np.array(tokens[3:], dtype=np.float64)
    except (IndexError, ValueError) as exc:
        raise ValueError(f"unreadable departure file {resolved}: {exc}") from None
    if values.size != ndep * (nlev + 1):
        raise ValueError(f"departure file {resolved}: expected {ndep} depths x (1 + {nlev} levels), got {values.size} values")
    return abundance, values[:ndep], values[ndep:].reshape(ndep, nlev)


def read_interpolated_model_log_tau(model_path: str) -> list[str]:
    """log tau5000 column (as written) of a model made by interpol_modeles ('ppINTERPOL'/'spINTERPOL')."""
    with open(model_path, "r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline().split()
        ndep = int(header[1])
        out = [handle.readline().split()[0] for _ in range(ndep)]
    if len(out) != ndep or not all(out):
        raise ValueError(f"interpolated model {model_path}: expected {ndep} depth lines")
    return out


def _corner_departures(
    candidates: Sequence[DepartureCandidate],
    abundance: float,
    *,
    tolerance: float | None,
    label: str,
) -> tuple[np.ndarray, list[tuple[str, float]]]:
    """Departures of one corner model at ``abundance``: linear between the two grid abundances around it.

    Outside the corner's abundance range the nearest edge is accepted only within ``tolerance``.
    Returns (coefficients [ndep, nlev], log tau of the files [ndep], [(file, weight), ...]).
    """
    grid = sorted(candidates, key=lambda c: c.abundance)
    lo, hi = grid[0].abundance, grid[-1].abundance
    if abundance < lo - 1e-6 or abundance > hi + 1e-6:
        edge = grid[0] if abundance < lo else grid[-1]
        off = abs(edge.abundance - abundance)
        if tolerance is None or off > tolerance + 1e-9:
            raise DeparturesOutOfRange(
                f"{label}: departures cover A={lo:+.3f}..{hi:+.3f}, not the needed {abundance:+.3f} "
                f"({off:.3f} dex beyond; abundance_tolerance={tolerance}). For a grid with one abundance per "
                "model use bracket_abundance='scaled'."
            )
        parts = [(edge.path, 1.0)]
    else:
        below = max((c for c in grid if c.abundance <= abundance + 1e-6), key=lambda c: c.abundance)
        above = min((c for c in grid if c.abundance >= abundance - 1e-6), key=lambda c: c.abundance)
        if above.abundance - below.abundance < 1e-9:
            parts = [(below.path, 1.0)]
        else:
            u = (abundance - below.abundance) / (above.abundance - below.abundance)
            parts = [(below.path, 1.0 - u), (above.path, u)]
    total, tau = None, None
    for path, weight in parts:
        _, tau, b = read_departure_ascii(path)
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(tau))):
            raise DeparturesInvalid(f"{label}: non-finite values in departure file {path}")
        total = weight * b if total is None else total + weight * b
    return total, tau, parts


def interpolate_bracket_departures(
    *,
    selector: NlteAsciiSelector,
    corner_stems: Sequence[str],
    corner_feh: Sequence[float],
    weights: Sequence[float],
    target_abundance: float,
    star_feh: float,
    model_log_tau: Sequence[str],
    output_root: str,
    name: str,
    corner_model_paths: Sequence[str] | None = None,
    tau_tolerance_dex: float | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Departure coefficients for an interpolated atmosphere, written as a TS ASCII file.

    The scheme of interpolator/interpol_modeles_nlte.f: the 8 corner models' departure coefficients are
    combined depth by depth (layer index) with the trilinear ``weights`` of the atmosphere interpolation,
    and the result is put on the interpolated model's log tau5000 (``model_log_tau``, the strings as
    written, so bsyn's tau check passes exactly). Unlike that program, which takes each corner's
    nearest-abundance record, a corner's departures are interpolated linearly in abundance (see
    ``selector.bracket_abundance`` for the abundance used at each corner). The file is labelled with
    ``target_abundance`` (bsyn requires the label to equal the star's abundance) and cached under
    ``output_root``; the same inputs give the same file. With ``corner_model_paths`` (MARCS files) and
    ``tau_tolerance_dex``, each used corner's departure depth scale must match its own model's log tau5
    within the tolerance (the check :func:`align_departure_tau` makes on a node), or ValueError.
    Returns (path, per-corner info).
    """
    if len(corner_stems) != 8 or len(weights) != 8 or len(corner_feh) != 8:
        raise ValueError("interpolate_bracket_departures needs 8 corners")
    index = _build_departure_index(selector.directory)
    corners: list[dict[str, Any]] = []
    total = None
    for stem, z_c, w in zip(corner_stems, corner_feh, weights):
        a_c = float(target_abundance)
        if selector.bracket_abundance == "scaled":
            a_c += float(z_c) - float(star_feh)
        if not w > 0.0:
            # A corner the target does not lean on (target on that bracket face) needs no departures.
            corners.append({"model_stem": stem, "weight": 0.0, "abundance": a_c, "files": []})
            continue
        candidates = index.get(stem)
        if not candidates:
            raise DeparturesNotFound(
                f"{selector.species}: no departure files for bracket corner {stem} in {selector.directory}"
            )
        b, dep_tau, parts = _corner_departures(candidates, a_c, tolerance=selector.abundance_tolerance,
                                               label=f"{selector.species} corner {stem}")
        if corner_model_paths is not None and tau_tolerance_dex is not None:
            model_tau = np.array([float(x) for x in read_marcs_log_tau5(corner_model_paths[len(corners)])])
            if model_tau.shape != dep_tau.shape or np.max(np.abs(model_tau - dep_tau)) > tau_tolerance_dex:
                worst = float(np.max(np.abs(model_tau - dep_tau))) if model_tau.shape == dep_tau.shape else float("inf")
                raise ValueError(
                    f"{selector.species}: departures for corner {stem} are on another depth scale than its model "
                    f"(|delta log tau5| up to {worst:.2e} dex > turbospectrum.nlte.tau_tolerance_dex={tau_tolerance_dex:g})"
                )
        if total is not None and b.shape != total.shape:
            raise ValueError(f"{selector.species}: corner {stem} has {b.shape} departures, others {total.shape}")
        corners.append({"model_stem": stem, "weight": float(w), "abundance": a_c, "files": parts})
        total = w * b if total is None else total + w * b
    if total is None:
        raise ValueError(f"{selector.species}: all bracket weights are zero")
    if total.shape[0] != len(model_log_tau):
        raise ValueError(
            f"{selector.species}: departures have {total.shape[0]} depths, the interpolated model {len(model_log_tau)}"
        )
    label = round(float(target_abundance), 3)
    key = "|".join([selector.species, f"{label:.3f}", ",".join(model_log_tau)] + [
        f"{p}:{c['weight'] * pw:.12g}" for c in corners for p, pw in c["files"]])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    target = os.path.join(_as_abspath(output_root), "nlte_interpolated", digest, f"{name}_abu{label:+.3f}.dat")
    if not os.path.isfile(target):
        lines = ["# parameter 1.0 1.0\n"] * 8  # bsyn reads exactly eight header lines
        lines += [f"{label:.4f}\n", f"{total.shape[0]}\n", f"{total.shape[1]}\n"]
        lines += [f" {t}\n" for t in model_log_tau]
        lines += ["  ".join(repr(float(v)) for v in row) + " \n" for row in total]
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
        os.replace(tmp, target)
    return target, corners


def _find_row_value(row_values: Mapping[str, Any], requested_key: str) -> Any:
    if requested_key in row_values:
        return row_values[requested_key]

    normalized_requested = _normalize_key(requested_key)
    for key, value in row_values.items():
        if _normalize_key(key) == normalized_requested:
            return value
    raise KeyError(requested_key)


def _canonical_species_symbol(raw_value: Any) -> str:
    text = str(raw_value if raw_value is not None else "").strip()
    if not text:
        return "Fe"

    if text.isdigit():
        atomic_number = int(text)
        if atomic_number in ATOMIC_SYMBOL_BY_NUMBER:
            return ATOMIC_SYMBOL_BY_NUMBER[atomic_number]
        raise ValueError(f"Unsupported atomic number for NLTE ASCII departures: {text}")

    normalized = _normalize_key(text)
    if normalized not in PERIODIC_TABLE:
        raise ValueError(f"Unsupported NLTE ASCII departure species: {raw_value!r}")
    symbol = ATOMIC_SYMBOL_BY_NUMBER[PERIODIC_TABLE[normalized]]
    return symbol


class DeparturesNotFound(FileNotFoundError):
    """The departure grid has nothing for this model (or abundance): a hole, not a configuration error."""


class DeparturesOutOfRange(ValueError):
    """A bracket corner's departures stop short of the abundance needed (the grid's edge at that model)."""


class DeparturesInvalid(DeparturesNotFound):
    """A departure file holds non-finite coefficients (a model the NLTE code did not converge): treated as a hole.

    Published grids have such files, e.g. the Ca MARCS grid at 2900-3100 K, [Fe/H] -3/-4 dwarfs; passed to bsyn
    they make the whole spectrum NaN."""


def require_finite_departures(path: str, label: str) -> None:
    """Raise DeparturesInvalid when the departure file at ``path`` has a non-finite log tau or coefficient."""
    _, tau, b = read_departure_ascii(path)
    bad = int(np.count_nonzero(~np.isfinite(b)) + np.count_nonzero(~np.isfinite(tau)))
    if bad:
        raise DeparturesInvalid(f"{label}: {bad} non-finite values in departure file {path}")


@dataclasses.dataclass(frozen=True)
class NlteAsciiSelector:
    directory: str
    species: str
    abundance_column: str
    abundance_scale: str
    solar_abundance: float | None
    match: str
    # Optional model atom file for this species. Empty: the species map
    # (nlte_info_file) must already list the species and its atom.
    model_atom: str = ""
    # None: the star takes the departure file's abundance (the original
    # behaviour). A value (dex): files within it of the star's abundance are a
    # match and the star keeps its own abundance; anything further is an error.
    abundance_tolerance: float | None = None
    # Interpolated atmospheres only: the abundance each of the 8 corner models'
    # departures is taken at. "absolute": the star's own A(X) at every corner
    # (the departure grid must cover it there; abundances in between are
    # interpolated linearly). "scaled": A(X) + ([Fe/H]_corner - [Fe/H]_star),
    # i.e. the star's [X/Fe] at every corner -- for grids with one abundance per
    # model (the Fe grid). Either way the corner-weighted mean is the star's A(X).
    bracket_abundance: str = "absolute"
    # What a star gets when the grid has no departures for its model or abundance (a hole, e.g. an unconverged
    # NLTE model, or a bracket corner whose abundances stop short of the one needed): "error" fails the star;
    # "lte" computes this species in LTE for that star and flags it.
    missing_departures: str = "error"


@dataclasses.dataclass(frozen=True)
class DepartureCandidate:
    model_stem: str
    abundance: float
    path: str


@dataclasses.dataclass(frozen=True)
class NlteInfoEntry:
    atomic_number: int
    element: str
    nlte_flag: str
    model_atom_file: str
    departure_file: str
    bin_flag: str


def normalize_nlte_ascii_selector(
    *,
    directory: Any,
    species: Any = None,
    abundance_column: Any = None,
    abundance_scale: Any = None,
    solar_abundance: Any = None,
    match: Any = None,
    model_atom: Any = None,
    abundance_tolerance: Any = None,
    bracket_abundance: Any = None,
    missing_departures: Any = None,
    base_dir: Any = None,
) -> NlteAsciiSelector | None:
    raw_directory = str(directory if directory is not None else "").strip()
    if not raw_directory:
        return None

    directory_path = _resolve_dir(raw_directory, base_dir)
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"NLTE ASCII departure directory not found: {directory_path}")
    if NLTE_ASCII_SPECIES_SEP in directory_path:
        raise ValueError(
            f"NLTE ASCII departure directory must not contain {NLTE_ASCII_SPECIES_SEP!r}: {directory_path}"
        )

    model_atom_path = ""
    raw_atom = str(model_atom if model_atom is not None else "").strip()
    if raw_atom:
        model_atom_path = _resolve_dir(raw_atom, base_dir)
        if not os.path.isfile(model_atom_path):
            raise FileNotFoundError(f"NLTE model atom not found: {model_atom_path}")
        if NLTE_ASCII_SPECIES_SEP in model_atom_path:
            raise ValueError(f"NLTE model atom path must not contain {NLTE_ASCII_SPECIES_SEP!r}: {model_atom_path}")

    species_symbol = _canonical_species_symbol(species)
    abundance_column_text = str(abundance_column if abundance_column is not None else "").strip() or "auto"
    abundance_scale_text = str(abundance_scale if abundance_scale is not None else "relative").strip().lower() or "relative"
    if abundance_scale_text not in {"relative", "absolute"}:
        raise ValueError(
            f"nlte_ascii abundance_scale must be 'relative' or 'absolute', got {abundance_scale!r}"
        )

    match_text = str(match if match is not None else "nearest").strip().lower() or "nearest"
    if match_text not in {"nearest", "exact"}:
        raise ValueError(f"nlte_ascii match must be 'nearest' or 'exact', got {match!r}")

    tolerance_value: float | None = None
    if abundance_tolerance not in (None, "", "none"):
        tolerance_value = _coerce_float(abundance_tolerance, label="nlte_ascii abundance_tolerance")
        if not (tolerance_value >= 0.0):
            raise ValueError(f"nlte_ascii abundance_tolerance must be >= 0, got {abundance_tolerance!r}")

    bracket_text = str(bracket_abundance if bracket_abundance is not None else "absolute").strip().lower() or "absolute"
    if bracket_text not in {"absolute", "scaled"}:
        raise ValueError(f"nlte_ascii bracket_abundance must be 'absolute' or 'scaled', got {bracket_abundance!r}")

    missing_text = str(missing_departures if missing_departures is not None else "error").strip().lower() or "error"
    if missing_text not in {"error", "lte"}:
        raise ValueError(f"nlte_ascii missing_departures must be 'error' or 'lte', got {missing_departures!r}")

    solar_value: float | None
    if solar_abundance in (None, "", "auto"):
        solar_value = None
    else:
        solar_value = _coerce_float(solar_abundance, label="nlte_ascii solar_abundance")

    if abundance_scale_text == "relative" and solar_value is None:
        species_key = _normalize_key(species_symbol)
        if species_key not in DEFAULT_SOLAR_ABUNDANCE:
            raise ValueError(
                f"No default solar abundance is available for species {species_symbol}; "
                "set --nlte-ascii-solar-abundance explicitly."
            )

    return NlteAsciiSelector(
        directory=directory_path,
        species=species_symbol,
        abundance_column=abundance_column_text,
        abundance_scale=abundance_scale_text,
        solar_abundance=solar_value,
        match=match_text,
        model_atom=model_atom_path,
        abundance_tolerance=tolerance_value,
        bracket_abundance=bracket_text,
        missing_departures=missing_text,
    )


def normalize_nlte_ascii_selectors(cfg: Any, *, base_dir: Any = None) -> list[NlteAsciiSelector]:
    """Selectors for an ``nlte_ascii_departures`` config value.

    ``cfg`` is one mapping (one NLTE species, the original form) or a list of
    mappings, one per species, each with the keys of the single form
    (``directory``, ``species``, ``abundance_column``, ``abundance_scale``,
    ``solar_abundance``, ``match``, optional ``model_atom``, ``abundance_tolerance``
    ``bracket_abundance`` and ``missing_departures``). Entries without a
    directory are skipped; a species listed twice is an error.
    """
    if cfg is None:
        return []
    items = [cfg] if isinstance(cfg, Mapping) else list(cfg)
    selectors: list[NlteAsciiSelector] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"nlte_ascii_departures entries must be mappings, got {item!r}")
        selector = normalize_nlte_ascii_selector(
            directory=item.get("directory"),
            species=item.get("species"),
            abundance_column=item.get("abundance_column"),
            abundance_scale=item.get("abundance_scale"),
            solar_abundance=item.get("solar_abundance"),
            match=item.get("match"),
            model_atom=item.get("model_atom"),
            abundance_tolerance=item.get("abundance_tolerance"),
            bracket_abundance=item.get("bracket_abundance"),
            missing_departures=item.get("missing_departures"),
            base_dir=base_dir,
        )
        if selector is not None:
            selectors.append(selector)
    species = [s.species for s in selectors]
    duplicates = sorted({sp for sp in species if species.count(sp) > 1})
    if duplicates:
        raise ValueError(f"nlte_ascii_departures lists species more than once: {', '.join(duplicates)}")
    return selectors


def build_nlte_ascii_selector_columns(
    row_count: int,
    selector: NlteAsciiSelector | Sequence[NlteAsciiSelector] | None,
) -> Dict[str, np.ndarray]:
    if selector is None:
        return {}
    if not isinstance(selector, NlteAsciiSelector):
        selectors = list(selector)
        if not selectors:
            return {}
        if len(selectors) == 1:
            return build_nlte_ascii_selector_columns(row_count, selectors[0])
        join = NLTE_ASCII_SPECIES_SEP.join
        values = {
            "nlte_ascii_departure_dir": join(s.directory for s in selectors),
            "nlte_ascii_departure_species": join(s.species for s in selectors),
            "nlte_ascii_abundance_column": join(s.abundance_column for s in selectors),
            "nlte_ascii_abundance_scale": join(s.abundance_scale for s in selectors),
            "nlte_ascii_match": join(s.match for s in selectors),
            "nlte_ascii_solar_abundance": join(
                "auto" if s.solar_abundance is None else repr(float(s.solar_abundance)) for s in selectors
            ),
            "nlte_ascii_model_atom": join(s.model_atom for s in selectors),
            "nlte_ascii_abundance_tolerance": join(
                "none" if s.abundance_tolerance is None else repr(float(s.abundance_tolerance)) for s in selectors
            ),
            "nlte_ascii_bracket_abundance": join(s.bracket_abundance for s in selectors),
            "nlte_ascii_missing_departures": join(s.missing_departures for s in selectors),
        }
        return {name: np.full(row_count, value, dtype=object) for name, value in values.items()}

    columns: Dict[str, np.ndarray] = {
        "nlte_ascii_departure_dir": np.full(row_count, selector.directory, dtype=object),
        "nlte_ascii_departure_species": np.full(row_count, selector.species, dtype=object),
        "nlte_ascii_abundance_column": np.full(row_count, selector.abundance_column, dtype=object),
        "nlte_ascii_abundance_scale": np.full(row_count, selector.abundance_scale, dtype=object),
        "nlte_ascii_match": np.full(row_count, selector.match, dtype=object),
    }
    if selector.solar_abundance is not None:
        columns["nlte_ascii_solar_abundance"] = np.full(
            row_count,
            selector.solar_abundance,
            dtype=np.float64,
        )
    if selector.model_atom:
        columns["nlte_ascii_model_atom"] = np.full(row_count, selector.model_atom, dtype=object)
    if selector.abundance_tolerance is not None:
        columns["nlte_ascii_abundance_tolerance"] = np.full(row_count, selector.abundance_tolerance, dtype=np.float64)
    if selector.bracket_abundance != "absolute":
        columns["nlte_ascii_bracket_abundance"] = np.full(row_count, selector.bracket_abundance, dtype=object)
    if selector.missing_departures != "error":
        columns["nlte_ascii_missing_departures"] = np.full(row_count, selector.missing_departures, dtype=object)
    return columns


def _row_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, float) and value != value:  # NaN from a missing float column
        return ""
    return str(value).strip()


def selectors_from_row(row_values: Mapping[str, Any]) -> list[NlteAsciiSelector]:
    """Every NLTE species selector stored in a row (see NLTE_ASCII_SPECIES_SEP)."""
    directories = _row_text(row_values.get("nlte_ascii_departure_dir"))
    if not directories:
        return []
    parts = {key: _row_text(row_values.get(key)).split(NLTE_ASCII_SPECIES_SEP) for key in NLTE_ASCII_CONTROL_KEYS}
    count = len(parts["nlte_ascii_departure_dir"])

    def part(key: str, index: int) -> Any:
        values = parts[key]
        if count == 1:
            # Single species: hand the original value through (floats stay floats).
            return row_values.get(key)
        if values == [""]:
            return None
        if len(values) != count:
            raise ValueError(
                f"row column {key} has {len(values)} {NLTE_ASCII_SPECIES_SEP!r}-separated values, "
                f"nlte_ascii_departure_dir has {count}"
            )
        return values[index] or None

    return normalize_nlte_ascii_selectors(
        [
            {
                "directory": part("nlte_ascii_departure_dir", i),
                "species": part("nlte_ascii_departure_species", i),
                "abundance_column": part("nlte_ascii_abundance_column", i),
                "abundance_scale": part("nlte_ascii_abundance_scale", i),
                "solar_abundance": part("nlte_ascii_solar_abundance", i),
                "match": part("nlte_ascii_match", i),
                "model_atom": part("nlte_ascii_model_atom", i),
                "abundance_tolerance": part("nlte_ascii_abundance_tolerance", i),
                "bracket_abundance": part("nlte_ascii_bracket_abundance", i),
                "missing_departures": part("nlte_ascii_missing_departures", i),
            }
            for i in range(count)
        ]
    )


def selector_from_row(row_values: Mapping[str, Any]) -> NlteAsciiSelector | None:
    """The row's selector when it names one NLTE species (None for none)."""
    selectors = selectors_from_row(row_values)
    if len(selectors) > 1:
        raise ValueError("row lists several NLTE species; use selectors_from_row")
    return selectors[0] if selectors else None


def resolve_absolute_abundance(
    row_values: Mapping[str, Any],
    selector: NlteAsciiSelector,
) -> tuple[float, str]:
    abundance_column = selector.abundance_column
    if _normalize_key(abundance_column) in {"", "auto"}:
        abundance_column = "feh" if _normalize_key(selector.species) == "fe" else _normalize_key(selector.species)

    if selector.abundance_scale == "absolute":
        raw_value = _find_row_value(row_values, abundance_column)
        return _coerce_float(raw_value, label=f"{abundance_column} absolute abundance"), abundance_column

    solar_abundance = selector.solar_abundance
    if solar_abundance is None:
        solar_abundance = DEFAULT_SOLAR_ABUNDANCE[_normalize_key(selector.species)]

    feh = _coerce_float(_find_row_value(row_values, "feh"), label="feh")
    if _normalize_key(abundance_column) == "feh":
        return solar_abundance + feh, abundance_column

    relative_value = _coerce_float(
        _find_row_value(row_values, abundance_column),
        label=f"{abundance_column} relative abundance",
    )
    return solar_abundance + feh + relative_value, abundance_column


@functools.lru_cache(maxsize=16)
def _build_departure_index(directory: str) -> dict[str, tuple[DepartureCandidate, ...]]:
    index: dict[str, list[DepartureCandidate]] = {}
    for entry in sorted(os.listdir(directory)):
        path = os.path.join(directory, entry)
        if not os.path.isfile(path):
            continue
        match = _FILENAME_RE.match(entry)
        if not match:
            continue
        model_stem = match.group("stem")
        abundance = float(match.group("abundance"))
        index.setdefault(model_stem, []).append(
            DepartureCandidate(model_stem=model_stem, abundance=abundance, path=path)
        )

    return {
        model_stem: tuple(sorted(candidates, key=lambda item: (item.abundance, item.path)))
        for model_stem, candidates in index.items()
    }


def select_departure_file(
    *,
    directory: str,
    model_stem: str,
    abundance: float,
    match: str,
) -> DepartureCandidate:
    index = _build_departure_index(directory)
    candidates = index.get(model_stem)
    if not candidates:
        available = ", ".join(sorted(index.keys())[:3])
        raise DeparturesNotFound(
            f"No NLTE ASCII departure files were found for model stem {model_stem!r} in {directory}. "
            f"Example stems present: {available or '<none>'}"
        )

    ranked = sorted(candidates, key=lambda item: (abs(item.abundance - abundance), item.abundance, item.path))
    best = ranked[0]
    if match == "exact" and abs(best.abundance - abundance) > _RELATIVE_FLOAT_TOL:
        raise DeparturesNotFound(
            f"No exact NLTE ASCII departure file found for model stem {model_stem!r} at abundance {abundance:+0.3f} "
            f"in {directory}"
        )
    return best


def _ensure_trailing_sep(path: str) -> str:
    if not path:
        return ""
    return path if path.endswith(os.sep) else f"{path}{os.sep}"


def _normalize_runtime_resource_dir(
    raw_path: str,
    *,
    base_info_path: str,
    fallback_dir_names: Sequence[str],
) -> str:
    """Map stale absolute NLTE-info roots onto the current checkout when possible."""
    preferred = _ensure_trailing_sep(_as_abspath(raw_path)) if raw_path else ""
    if preferred and os.path.isdir(preferred):
        return preferred

    data_root = os.path.dirname(_as_abspath(base_info_path))
    candidates: list[str] = []
    preferred_leaf = os.path.basename(os.path.normpath(str(raw_path or "")))
    if preferred_leaf:
        candidates.append(os.path.join(data_root, preferred_leaf))
    candidates.extend(os.path.join(data_root, name) for name in fallback_dir_names)

    seen: set[str] = set()
    for candidate in candidates:
        resolved = _ensure_trailing_sep(os.path.abspath(candidate))
        if resolved in seen:
            continue
        seen.add(resolved)
        if os.path.isdir(resolved):
            return resolved

    return preferred


def parse_nlte_info_file(path: str) -> tuple[str, str, list[NlteInfoEntry]]:
    resolved_path = _as_abspath(path)
    resolved_dir = os.path.dirname(resolved_path)

    def _resolve_info_path(raw_value: str) -> str:
        expanded = os.path.expanduser(os.path.expandvars(str(raw_value).strip()))
        if not expanded:
            return ""
        if os.path.isabs(expanded):
            return _ensure_trailing_sep(os.path.abspath(expanded))
        return _ensure_trailing_sep(os.path.abspath(os.path.join(resolved_dir, expanded)))

    with open(resolved_path, "r", encoding="utf-8") as handle:
        lines = handle.readlines()

    path_model = ""
    path_depart = ""
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("# path for model atom files") and idx + 1 < len(lines):
            path_model = _resolve_info_path(lines[idx + 1].strip())
        if stripped.startswith("# path for departure files") and idx + 1 < len(lines):
            path_depart = _resolve_info_path(lines[idx + 1].strip())

    entries: list[NlteInfoEntry] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = shlex.split(stripped, comments=False, posix=True)
        if len(tokens) < 6:
            continue
        try:
            atomic_number = int(tokens[0])
        except ValueError:
            continue
        entries.append(
            NlteInfoEntry(
                atomic_number=atomic_number,
                element=tokens[1],
                nlte_flag=tokens[2],
                model_atom_file=tokens[3],
                departure_file=tokens[4],
                bin_flag=tokens[5],
            )
        )

    if not path_model:
        raise ValueError(f"Could not find model-atom path header in NLTE info file: {resolved_path}")
    if not path_depart:
        raise ValueError(f"Could not find departure-file path header in NLTE info file: {resolved_path}")
    return path_model, path_depart, entries

def _stage_departure_file(src: str, dst: str, *, prefer_copy: bool = False) -> None:
    if os.path.lexists(dst):
        if os.path.isfile(dst):
            return
        os.unlink(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if prefer_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _target_departure_cache_name(source_path: str, *, atomic_number: int) -> str:
    source_name = os.path.basename(source_path)
    _, ext = os.path.splitext(source_name)
    digest = hashlib.sha256(_as_abspath(source_path).encode("utf-8")).hexdigest()[:16]
    abundance_suffix = ""
    match = _FILENAME_RE.match(source_name)
    if match:
        abundance_suffix = f"_abu{match.group('abundance')}"
    return f"z{atomic_number:02d}_{digest}{abundance_suffix}{ext or '.dat'}"


def _materialized_nlte_info_is_complete(
    info_path: str,
    *,
    expected_departure_names: Mapping[int, str],
) -> bool:
    try:
        model_path, departure_path, entries = parse_nlte_info_file(info_path)
    except Exception:
        return False

    if not model_path or not os.path.isdir(model_path):
        return False

    found: set[int] = set()
    for entry in entries:
        model_atom_name = str(entry.model_atom_file).strip()
        departure_name = str(entry.departure_file).strip()
        is_target = entry.atomic_number in expected_departure_names
        if is_target:
            found.add(entry.atomic_number)
            if departure_name != expected_departure_names[entry.atomic_number]:
                return False
            if model_atom_name and not os.path.isfile(os.path.join(model_path, model_atom_name)):
                return False

        requires_materialized_departure = (
            bool(departure_name)
            and (is_target or str(entry.nlte_flag).strip().lower().startswith("nlte"))
        )
        if requires_materialized_departure:
            staged_path = os.path.join(departure_path, departure_name)
            if not os.path.isfile(staged_path):
                return False

    return found == set(expected_departure_names)


def materialize_nlte_info_with_departure_override(
    *,
    base_info_path: str,
    selector: NlteAsciiSelector,
    departure_file_path: str,
    output_root: str,
) -> str:
    """One-species form of :func:`materialize_nlte_info_with_departure_overrides`."""
    return materialize_nlte_info_with_departure_overrides(
        base_info_path=base_info_path,
        overrides=[(selector, departure_file_path)],
        output_root=output_root,
    )


def materialize_nlte_info_with_departure_overrides(
    *,
    base_info_path: str,
    overrides: Sequence[tuple[NlteAsciiSelector, str]],
    output_root: str,
    lte_species: Sequence[str] = (),
) -> str:
    """Write a species map that puts every override species in NLTE.

    Species in ``lte_species`` (symbols) are set to ``'lte'`` if the base map lists them: a star whose
    grid has no departures for that species (``missing_departures='lte'``) gets it in LTE.

    Each ``(selector, departure file)`` pair sets that species to ``'nlte'``
    with the given ASCII departure file (copied into the cache, so bsyn does not
    depend on the source directory). Species the base map lists but that are not
    overridden keep their entry. An override species missing from the base map
    is added when its selector names a ``model_atom``, else it is an error.

    bsyn reads one model-atom directory, so when any selector names its own
    model atom, every atom the map needs is linked into one cached directory.
    The result is cached by content and reused when complete.
    """
    resolved_base = _as_abspath(base_info_path)
    targets: dict[int, tuple[NlteAsciiSelector, str, str]] = {}
    for selector, departure_file_path in overrides:
        z = PERIODIC_TABLE[_normalize_key(selector.species)]
        if z in targets:
            raise ValueError(f"species {selector.species} is overridden twice")
        resolved_departure = _as_abspath(departure_file_path)
        targets[z] = (
            selector,
            resolved_departure,
            _target_departure_cache_name(resolved_departure, atomic_number=z),
        )
    lte_z = {PERIODIC_TABLE[_normalize_key(sp)] for sp in lte_species}
    if lte_z & set(targets):
        raise ValueError("a species cannot be both NLTE and LTE")
    if not targets and not lte_z:
        raise ValueError("no NLTE departure overrides given")

    key = "|".join(
        f"{z}:{sel.species}:{dep}:{_as_abspath(sel.model_atom) if sel.model_atom else ''}"
        for z, (sel, dep, _) in sorted(targets.items())
    )
    if len(targets) == 1 and not next(iter(targets.values()))[0].model_atom:
        # Keep the cache key of the one-species form unchanged.
        sel, dep, _ = next(iter(targets.values()))
        key = f"{sel.species}|{dep}"
    if lte_z:
        key += "|lte:" + ",".join(str(z) for z in sorted(lte_z))
    digest = hashlib.sha256(f"{resolved_base}|{key}".encode("utf-8")).hexdigest()[:16]
    target_root = os.path.join(_as_abspath(output_root), "nlte_ascii_info_cache", digest)
    info_path = os.path.join(target_root, "SPECIES_LTE_NLTE.dat")
    expected_names = {z: name for z, (_, _, name) in targets.items()}
    if os.path.isfile(info_path) and _materialized_nlte_info_is_complete(
        info_path,
        expected_departure_names=expected_names,
    ):
        return info_path

    model_path, departure_path, entries = parse_nlte_info_file(resolved_base)
    model_path = _normalize_runtime_resource_dir(
        model_path,
        base_info_path=resolved_base,
        fallback_dir_names=("ATOM", "ATOMS"),
    )
    departure_path = _normalize_runtime_resource_dir(
        departure_path,
        base_info_path=resolved_base,
        fallback_dir_names=("DEP", "departures", "DEPARTURES"),
    )
    staged_departure_dir = os.path.join(target_root, "departures")
    os.makedirs(staged_departure_dir, exist_ok=True)

    # (atom file name in the map, source path) for atoms named by selectors.
    own_atoms = {
        z: (os.path.basename(sel.model_atom), _as_abspath(sel.model_atom))
        for z, (sel, _, _) in targets.items()
        if sel.model_atom
    }

    rewritten_entries: list[NlteInfoEntry] = []
    found: set[int] = set()
    for entry in entries:
        original_departure_name = str(entry.departure_file).strip()
        rewritten = entry
        source_path = ""
        if entry.atomic_number in lte_z:
            rewritten_entries.append(dataclasses.replace(entry, nlte_flag="lte"))
            continue
        if entry.atomic_number in targets:
            found.add(entry.atomic_number)
            _, source_path, cache_name = targets[entry.atomic_number]
            rewritten = dataclasses.replace(
                entry,
                nlte_flag="nlte",
                departure_file=cache_name,
                bin_flag="ascii",
                model_atom_file=own_atoms.get(entry.atomic_number, (entry.model_atom_file, ""))[0],
            )
        elif original_departure_name:
            source_path = os.path.join(departure_path, original_departure_name)

        if source_path:
            is_target = entry.atomic_number in targets
            if os.path.isfile(source_path):
                _stage_departure_file(
                    source_path,
                    os.path.join(staged_departure_dir, rewritten.departure_file),
                    prefer_copy=is_target,
                )
            elif is_target or str(entry.nlte_flag).strip().lower().startswith("nlte"):
                raise FileNotFoundError(
                    f"Referenced NLTE departure file does not exist: {source_path or original_departure_name}"
                )
        rewritten_entries.append(rewritten)

    for z, (selector, source_path, cache_name) in sorted(targets.items()):
        if z in found:
            continue
        if z not in own_atoms:
            raise KeyError(
                f"Species {selector.species} (Z={z}) was not found in base NLTE info file {resolved_base}; "
                "list it there or give its model_atom in nlte_ascii_departures"
            )
        _stage_departure_file(source_path, os.path.join(staged_departure_dir, cache_name), prefer_copy=True)
        rewritten_entries.append(
            NlteInfoEntry(
                atomic_number=z,
                element=selector.species,
                nlte_flag="nlte",
                model_atom_file=own_atoms[z][0],
                departure_file=cache_name,
                bin_flag="ascii",
            )
        )

    atom_dir = model_path
    if own_atoms:
        atom_dir = os.path.join(target_root, "atoms")
        os.makedirs(atom_dir, exist_ok=True)
        for entry in rewritten_entries:
            name = str(entry.model_atom_file).strip()
            if not name:
                continue
            if entry.atomic_number in own_atoms:
                src = own_atoms[entry.atomic_number][1]
            elif str(entry.nlte_flag).strip().lower().startswith("nlte"):
                src = os.path.join(model_path, name)
            else:
                continue
            if not os.path.isfile(src):
                raise FileNotFoundError(f"NLTE model atom not found: {src}")
            dst = os.path.join(atom_dir, name)
            if os.path.lexists(dst) and os.path.realpath(dst) != os.path.realpath(src):
                raise ValueError(f"two different model atoms are both named {name}")
            _stage_departure_file(src, dst)

    os.makedirs(target_root, exist_ok=True)
    temp_info_path = f"{info_path}.tmp-{os.getpid()}"
    with open(temp_info_path, "w", encoding="utf-8") as handle:
        handle.write("# Auto-generated by nlte_ascii_departures.py\n")
        handle.write("# path for model atom files     ! don't change this line !\n")
        handle.write(f"{_ensure_trailing_sep(atom_dir)}\n")
        handle.write("#\n")
        handle.write("# path for departure files      ! don't change this line !\n")
        handle.write(f"{_ensure_trailing_sep(staged_departure_dir)}\n")
        handle.write("#\n")
        handle.write("# atomic (N)LTE setup\n")
        for entry in rewritten_entries:
            handle.write(
                f"{entry.atomic_number}\t'{entry.element}'\t'{entry.nlte_flag}'\t"
                f"'{entry.model_atom_file}'\t'{entry.departure_file}' '{entry.bin_flag}'\n"
            )
    os.replace(temp_info_path, info_path)

    return info_path


_NLTE_INFO_PATH_HEADERS = (
    "# path for model atom files",
    "# path for departure files",
)


def ensure_nlte_info_paths_slash_terminated(
    *,
    base_info_path: str,
    output_root: str,
) -> str:
    """Return an NLTE info file whose `# path for …` lines end with `/`.

    Fortran `read_nlteinfofile.f` concatenates the directory and filename
    without a separator, so a missing trailing slash yields a broken path like
    `ATOMSatom.fe607a`. If the source file is already slash-terminated, the
    source path is returned unchanged. Otherwise a normalized copy is cached
    under `output_root/nlte_info_normalized/<hash>/` and that path is returned.
    """
    resolved = _as_abspath(base_info_path)
    with open(resolved, "r", encoding="utf-8") as handle:
        lines = handle.readlines()

    def _path_line_needs_slash(idx: int) -> bool:
        if idx + 1 >= len(lines):
            return False
        value = lines[idx + 1].rstrip("\n\r").rstrip()
        return bool(value) and not value.endswith("/")

    header_indices: list[int] = []
    needs_fix = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if any(stripped.startswith(h) for h in _NLTE_INFO_PATH_HEADERS):
            header_indices.append(idx)
            if _path_line_needs_slash(idx):
                needs_fix = True

    if not needs_fix:
        return resolved

    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    target_root = os.path.join(_as_abspath(output_root), "nlte_info_normalized", digest)
    target_path = os.path.join(target_root, os.path.basename(resolved) or "SPECIES_LTE_NLTE.dat")
    if os.path.isfile(target_path):
        return target_path

    os.makedirs(target_root, exist_ok=True)
    new_lines = list(lines)
    for header_idx in header_indices:
        path_line_idx = header_idx + 1
        if path_line_idx >= len(new_lines):
            continue
        original = new_lines[path_line_idx]
        value = original.rstrip("\n\r")
        stripped_value = value.rstrip()
        if not stripped_value or stripped_value.endswith("/"):
            continue
        trailing = original[len(value):]
        new_lines[path_line_idx] = stripped_value + "/" + trailing

    temp_path = f"{target_path}.tmp-{os.getpid()}"
    with open(temp_path, "w", encoding="utf-8") as handle:
        handle.writelines(new_lines)
    os.replace(temp_path, target_path)
    return target_path
