import os
import sys
import subprocess
import multiprocessing
import time
import glob
import logging
import re
import hashlib
import shutil
import tempfile
import dataclasses
import functools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List, Tuple, Optional, Dict, Iterator, Mapping, Sequence
import json
import csv
from datetime import datetime

try:
    from .nlte_ascii_departures import (
        NLTE_ASCII_CONTROL_KEYS,
        ensure_nlte_info_paths_slash_terminated,
        materialize_nlte_info_with_departure_overrides,
        read_departure_file_abundance,
        relabel_departure_abundance,
        interpolate_bracket_departures,
        DeparturesNotFound,
        DeparturesOutOfRange,
        require_finite_departures,
        DEFAULT_SOLAR_ABUNDANCE,
        read_interpolated_model_log_tau,
        read_marcs_log_tau5,
        align_departure_tau,
        resolve_absolute_abundance,
        select_departure_file,
        selectors_from_row,
    )
except ImportError:
    from nlte_ascii_departures import (
        NLTE_ASCII_CONTROL_KEYS,
        ensure_nlte_info_paths_slash_terminated,
        materialize_nlte_info_with_departure_overrides,
        read_departure_file_abundance,
        relabel_departure_abundance,
        interpolate_bracket_departures,
        DeparturesNotFound,
        DeparturesOutOfRange,
        require_finite_departures,
        DEFAULT_SOLAR_ABUNDANCE,
        read_interpolated_model_log_tau,
        read_marcs_log_tau5,
        align_departure_tau,
        resolve_absolute_abundance,
        select_departure_file,
        selectors_from_row,
    )

# =============================================================================
# CONFIGURATION
# =============================================================================

def _strip_private_keys(obj):
    """Recursively remove JSON keys starting with '_' (e.g. _comment, _note)."""
    if isinstance(obj, dict):
        return {
            k: _strip_private_keys(v)
            for k, v in obj.items()
            if not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    return obj


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}
    return bool(value)


def _normalize_output_mode(raw: Any) -> str:
    text = str(raw if raw is not None else "Flux").strip().lower()
    if text == "intensity":
        return "Intensity"
    if text == "flux":
        return "Flux"
    raise ValueError(f"output_mode must be 'Flux' or 'Intensity', got {raw!r}")


def _expand_path_text(value: Any) -> str:
    return os.path.expanduser(os.path.expandvars(str(value or "").strip()))


def _resolve_path_from_base(value: Any, *, base_dir: str) -> str:
    expanded = _expand_path_text(value)
    if not expanded:
        return ""
    if os.path.isabs(expanded):
        return os.path.abspath(expanded)
    return os.path.abspath(os.path.join(base_dir, expanded))


class LinelistValidationError(ValueError):
    """Raised when configured linelist files fail upfront validation."""


_TURBOSPECTRUM_ERROR_RE = re.compile(
    r"\b(error|failed|exception|segmentation|traceback|forrtl|abort|fatal|severe|cannot|can't)\b|^\s*stop\b",
    flags=re.IGNORECASE,
)


def _extract_turbospectrum_log_excerpt(
    log_file: str,
    *,
    max_lines: int = 12,
    max_chars: int = 1200,
) -> str:
    if not log_file or not os.path.isfile(log_file):
        return ""

    try:
        with open(log_file, "r", encoding="utf-8", errors="replace") as handle:
            lines = [re.sub(r"\s+", " ", line).strip() for line in handle if line.strip()]
    except OSError as exc:
        return f"log unreadable: {exc}"

    if not lines:
        return ""

    interesting = [line for line in lines if _TURBOSPECTRUM_ERROR_RE.search(line)]
    excerpt_lines = interesting[-max_lines:] if interesting else lines[-max_lines:]
    excerpt = " | ".join(excerpt_lines)
    if len(excerpt) > max_chars:
        excerpt = f"{excerpt[: max_chars - 3]}..."
    return excerpt


def _with_turbospectrum_log_context(message: str, log_file: str) -> str:
    parts = [str(message).strip()]
    if log_file:
        parts.append(f"log={log_file}")
    excerpt = _extract_turbospectrum_log_excerpt(log_file)
    if excerpt:
        parts.append(f"excerpt={excerpt}")
    return "; ".join(part for part in parts if part)


def _normalize_config_dict(cfg_data: dict, default_project_root: str) -> dict:
    """
    Normalize config JSON to the flat schema expected by TurbospectrumConfig.

    Supports both:
    - legacy flat configs (already matching TurbospectrumConfig fields)
    - comprehensive nested configs (configs/synthesis/config_sample_comprehensive.json)
    """
    cfg_data = _strip_private_keys(cfg_data or {})

    has_nested_sections = any(
        key in cfg_data for key in ("paths", "executables", "synthesis_parameters", "nlte")
    )
    if not has_nested_sections:
        if not cfg_data.get("project_root"):
            cfg_data["project_root"] = default_project_root
        if "output_mode" not in cfg_data:
            if "calculate_intensity" in cfg_data or "compute_intensity" in cfg_data:
                cfg_data["output_mode"] = "Intensity" if _as_bool(
                    cfg_data.get("calculate_intensity", cfg_data.get("compute_intensity"))
                ) else "Flux"
            elif "intensity_flux" in cfg_data:
                cfg_data["output_mode"] = _normalize_output_mode(cfg_data.get("intensity_flux"))
            else:
                cfg_data["output_mode"] = "Flux"
        else:
            cfg_data["output_mode"] = _normalize_output_mode(cfg_data.get("output_mode"))
        cfg_data.pop("calculate_intensity", None)
        cfg_data.pop("compute_intensity", None)
        cfg_data.pop("intensity_flux", None)

        mu_sampling = cfg_data.get("mu_sampling", {}) or {}
        if not isinstance(mu_sampling, dict):
            mu_sampling = {}
        # Do NOT force an Intensity default of mode="random" here. The per-row
        # consumer (run_turbospectrum_shard.py)
        # pick "nearest" when the row carries a target mu and "random" only when
        # it does not. Forcing "random" at load time would defeat that and make
        # each row select an arbitrary mu instead of its requested one.
        cfg_data["mu_sampling"] = mu_sampling
        return cfg_data

    flat: dict = {}
    cfg_project_root = cfg_data.get("project_root", default_project_root)
    if not cfg_project_root:
        cfg_project_root = default_project_root
    flat["project_root"] = cfg_project_root
    flat["compiler"] = cfg_data.get("compiler", "gf")
    flat["force"] = cfg_data.get("force", False)
    flat["max_workers"] = cfg_data.get("max_workers", None)
    flat["worker_memory_gb"] = cfg_data.get("worker_memory_gb", None)
    flat["worker_memory_reserve_gb"] = cfg_data.get("worker_memory_reserve_gb", 8.0)

    executables = cfg_data.get("executables", {}) or {}
    flat["babsma_exec"] = executables.get("babsma_exec", "babsma_lu")
    flat["bsyn_exec"] = executables.get("bsyn_exec", "bsyn_lu")
    flat["interpol_exec"] = executables.get("interpol_exec", "interpol_modeles")
    flat["babsma_path"] = executables.get("babsma_path", cfg_data.get("babsma_path", ""))
    flat["bsyn_path"] = executables.get("bsyn_path", cfg_data.get("bsyn_path", ""))
    flat["interpol_path"] = executables.get("interpol_path", cfg_data.get("interpol_path", ""))

    paths = cfg_data.get("paths", {}) or {}
    flat["model_atmosphere_path"] = paths.get("model_atmosphere_path", "")
    flat["linelist_path"] = paths.get("linelist_path", "")
    flat["linelist_files"] = paths.get("linelist_files", None)
    flat["output_dir"] = paths.get("output_dir", "")
    flat["log_dir"] = paths.get("log_dir", "")
    flat["tmp_dir"] = paths.get("tmp_dir", "")
    flat["model_opac_dir"] = paths.get("model_opac_dir", "COM/contopac")

    synthesis = cfg_data.get("synthesis_parameters", {}) or {}
    flat["lambda_min"] = synthesis.get("lambda_min", 4000.0)
    flat["lambda_max"] = synthesis.get("lambda_max", 8000.0)
    flat["lambda_step"] = synthesis.get("lambda_step", 0.1)
    # BSYN control parameter (historically hardcoded to 300.00 in shell/python runners).
    # Accept explicit config override when present.
    flat["resolution"] = synthesis.get("resolution", cfg_data.get("resolution", 300.0))
    if "output_mode" in synthesis:
        output_mode = _normalize_output_mode(synthesis.get("output_mode"))
    elif "intensity_flux" in synthesis:
        output_mode = _normalize_output_mode(synthesis.get("intensity_flux"))
    else:
        output_mode = "Intensity" if _as_bool(
            synthesis.get("calculate_intensity", synthesis.get("compute_intensity", False))
        ) else "Flux"
    flat["output_mode"] = output_mode
    flat["mu_angles"] = synthesis.get("mu_angles", []) or []
    # Optional: choose a subset of mu points from an Intensity spectrum.
    # This is used by the Zarr-grid synthesis scripts when reading Turbospectrum outputs.
    mu_sampling = synthesis.get("mu_sampling", {}) or {}
    if not isinstance(mu_sampling, dict):
        mu_sampling = {}
    # Leave mode unset for Intensity; the per-row consumer resolves it to
    # "nearest" (target mu present) or "random" (no target). See note above.
    flat["mu_sampling"] = mu_sampling

    top_nlte_cfg = cfg_data.get("nlte", {}) or {}
    paths_nlte_cfg = paths.get("nlte", {}) or {}
    top_has_content = bool(top_nlte_cfg.get("enabled")) or bool(
        str(top_nlte_cfg.get("nlte_info_file", "")).strip()
    )
    if not top_has_content and paths_nlte_cfg:
        logging.getLogger("turbospectrum").warning(
            "Config places NLTE settings under 'paths.nlte'; prefer top-level "
            "'turbospectrum.nlte'. Reading from 'paths.nlte' as a fallback."
        )
        nlte_cfg = paths_nlte_cfg
    else:
        nlte_cfg = top_nlte_cfg
    flat["nlte"] = nlte_cfg.get("enabled", False)
    flat["nlte_info_file"] = nlte_cfg.get("nlte_info_file", "")
    if "tau_tolerance_dex" in nlte_cfg:
        flat["nlte_tau_tolerance_dex"] = nlte_cfg["tau_tolerance_dex"]

    provenance_cfg = cfg_data.get("provenance", {}) or {}
    model_atmosphere_cfg = cfg_data.get("model_atmosphere", {}) or {}

    def _first_nonempty(*values, default: str = ""):
        for value in values:
            if value is None:
                continue
            if isinstance(value, str):
                text = value.strip()
                if text:
                    return text
                continue
            return value
        return default

    geometry_from_model_cfg = model_atmosphere_cfg.get("geometry")
    if geometry_from_model_cfg in (None, "") and "spherical" in model_atmosphere_cfg:
        try:
            geometry_from_model_cfg = "spherical" if bool(model_atmosphere_cfg.get("spherical")) else "plane_parallel"
        except Exception:
            geometry_from_model_cfg = ""

    # Prefer explicit provenance overrides, then direct config fields, then nearby
    # sections (paths/model_atmosphere) to avoid duplicate provenance declarations.
    flat["linelist_version"] = _first_nonempty(
        provenance_cfg.get("linelist_version"),
        cfg_data.get("linelist_version"),
        paths.get("linelist_version"),
    )
    flat["linelist_sha256"] = _first_nonempty(
        provenance_cfg.get("linelist_sha256"),
        cfg_data.get("linelist_sha256"),
        paths.get("linelist_sha256"),
        paths.get("linelist_checksum"),
    )
    flat["linelist_preprocessing"] = _first_nonempty(
        provenance_cfg.get("linelist_preprocessing"),
        cfg_data.get("linelist_preprocessing"),
        paths.get("linelist_preprocessing"),
    )
    flat["atmosphere_geometry"] = _first_nonempty(
        provenance_cfg.get("atmosphere_geometry"),
        cfg_data.get("atmosphere_geometry"),
        geometry_from_model_cfg,
    )
    flat["atmosphere_version"] = _first_nonempty(
        provenance_cfg.get("atmosphere_version"),
        cfg_data.get("atmosphere_version"),
        model_atmosphere_cfg.get("version"),
        paths.get("model_atmosphere_version"),
    )
    flat["atmosphere_sha256"] = _first_nonempty(
        provenance_cfg.get("atmosphere_sha256"),
        cfg_data.get("atmosphere_sha256"),
        model_atmosphere_cfg.get("sha256"),
        paths.get("model_atmosphere_sha256"),
    )
    flat["synthesis_code_version"] = _first_nonempty(
        provenance_cfg.get("synthesis_code_version"),
        cfg_data.get("synthesis_code_version"),
    )
    flat["spice_version"] = _first_nonempty(
        provenance_cfg.get("spice_version"),
        cfg_data.get("spice_version"),
    )
    flat["environment_capture"] = _first_nonempty(
        provenance_cfg.get("environment_capture"),
        cfg_data.get("environment_capture"),
        default="pip_freeze",
    )

    # Grid points: accept either legacy [[teff, logg, feh, turb_str], ...]
    # or comprehensive objects [{teff, logg, feh, microturb_str}, ...]
    grid_points = cfg_data.get("grid_points", []) or []
    normalized_points: List[Tuple] = []
    for point in grid_points:
        if isinstance(point, (list, tuple)) and len(point) >= 4:
            try:
                normalized_points.append((int(point[0]), float(point[1]), float(point[2]), str(point[3]).strip()))
            except Exception:
                continue
        elif isinstance(point, dict):
            if "teff" not in point or "logg" not in point or "feh" not in point:
                continue
            try:
                teff = int(point["teff"])
                logg = float(point["logg"])
                feh = float(point["feh"])
            except Exception:
                continue
            turb_str = point.get("microturb_str") or point.get("t_value") or point.get("turb") or "01"
            normalized_points.append((teff, logg, feh, str(turb_str).strip()))

    flat["grid_points"] = normalized_points
    flat["grid_points_file"] = cfg_data.get("grid_points_file", "")

    # Element columns sampled as [X/Fe] (see TurbospectrumConfig.relative_abundances).
    abundances_cfg = cfg_data.get("abundances", {}) or {}
    if "relative" in abundances_cfg:
        flat["relative_abundances"] = abundances_cfg["relative"]

    # Atmosphere selection (see TurbospectrumConfig.atmosphere_selection).
    for key in ("selection", "turb_label", "max_widen", "spherical_below_logg", "max_snap"):
        if key in model_atmosphere_cfg:
            flat[f"atmosphere_{key}"] = model_atmosphere_cfg[key]

    return flat


@dataclass
class TurbospectrumConfig:
    # Paths
    project_root: str
    compiler: str = "gf"  # 'gf' or 'intel'
    # NLTE options
    nlte: bool = False
    nlte_info_file: str = ""
    # Largest |delta log tau5| between a departure file and its MARCS model that
    # is accepted by relabelling the file's depth column with the model's
    # (config: turbospectrum.nlte.tau_tolerance_dex). Some published departure
    # grids were computed on a slightly different model version (offsets of a
    # few 1e-4 dex), which bsyn rejects outright. 0 restores bsyn's own check.
    nlte_tau_tolerance_dex: float = 1e-3
    force: bool = False
    
    # Input Directories (Absolute paths recommended)
    model_atmosphere_path: str = ""
    linelist_path: str = ""
    linelist_files: List[str] = None

    # Atmosphere selection (config: turbospectrum.model_atmosphere.selection etc.).
    #   "nearest"     - exact MARCS file if present, else nearest-neighbour snap.
    #   "interpolate" - interpol_modeles over the 8 MARCS models bracketing
    #       (teff, logg, feh), all at the single t-label atmosphere_turb_label
    #       (the atmosphere microturbulence is fixed; vmicro only enters bsyn).
    #       Spherical 1 Msun models below atmosphere_spherical_below_logg,
    #       plane-parallel at and above it. Brackets with a missing corner
    #       (unconverged MARCS models) may widen by at most atmosphere_max_widen
    #       node steps in total; rows with no complete bracket fail.
    atmosphere_selection: str = "nearest"
    atmosphere_turb_label: str = "02"
    atmosphere_max_widen: int = 1
    atmosphere_spherical_below_logg: float = 3.0
    # Optional limit on how far the atmosphere actually used may sit from the
    # requested point, per axis: {"teff": K, "logg": dex, "feh": dex}. A row
    # whose resolved atmosphere is further away on any listed axis fails (and is
    # dropped and reported by the merge) instead of being synthesised on the
    # wrong model. Axes left out are unlimited; {} / None disables the check.
    # {"teff": 0, "logg": 0, "feh": 0} demands an exact MARCS node. Applies to
    # the nearest-neighbour snap; interpolated atmospheres sit at the request.
    atmosphere_max_snap: Optional[Dict[str, float]] = None

    # Element columns that hold [X/Fe] rather than an absolute log eps (config:
    # turbospectrum.abundances.relative, e.g. ["ca", "mg", "si"]). bsyn gets
    # A(X) = A(X)_sun + [Fe/H] + [X/Fe], with the Magg et al. 2022 solar values bsyn
    # itself uses (ABUND_SOURCE magg). [X/Fe] is the element's total: for alpha
    # elements it replaces, not adds to, the [alpha/Fe] scaling. c, n, o are
    # always [X/Fe] (o on top of [alpha/Fe]) and need not be listed; element
    # columns not listed stay absolute.
    relative_abundances: Optional[List[str]] = None

    # Output Directories
    output_dir: str = ""
    log_dir: str = ""
    tmp_dir: str = ""
    
    # Executable Names
    babsma_exec: str = "babsma_lu"
    bsyn_exec: str = "bsyn_lu"
    interpol_exec: str = "interpol_modeles"
    # Optional explicit executable paths. When provided, these override the
    # corresponding executable-name fields and preserve absolute paths.
    babsma_path: str = ""
    bsyn_path: str = ""
    interpol_path: str = ""

    # Output mode
    output_mode: str = "Flux"
    mu_angles: List[float] = field(default_factory=list)
    # Optional path to a `mupoints.dat` file (line 1: count, line 2: mu values).
    # When set and output_mode='Intensity', bsyn computes intensities at exactly
    # those mu points instead of the 12 Gauss-Radau default.
    mu_points_file: str = ""
    # Optional post-processing configuration for intensity outputs.
    # Expected shape (all keys optional):
    #   {"mode": "nearest", "count": 1, "seed": 123, "min": 0.0, "max": 1.0, "reduce": "first"}
    # mode values:
    #   "nearest" / "target" / "exact" - with a per-row target mu, bsyn is invoked
    #       with MU-POINTS=[target_mu] so the spectrum is synthesised at exactly
    #       that mu; the post-selection then trivially returns the single column.
    #   "random" - pick a uniformly random mu column (no target).
    #   "none" - no post-selection (Flux, or all 12 default columns kept).
    mu_sampling: Dict[str, Any] = field(default_factory=dict)

    # Synthesis Parameters
    lambda_min: float = 4000
    lambda_max: float = 8000
    lambda_step: float = 0.1
    resolution: float = 300.0
    model_opac_dir: str = "COM/contopac"
    # Optional provenance metadata used to populate DATA_SCHEMA.md manifests.
    linelist_version: str = ""
    linelist_sha256: str = ""
    linelist_preprocessing: str = ""
    atmosphere_geometry: str = ""
    atmosphere_version: str = ""
    atmosphere_sha256: str = ""
    synthesis_code_version: str = ""
    spice_version: str = ""
    # Controls provenance environment capture; options: pip_freeze, conda_env_export, auto.
    environment_capture: str = "pip_freeze"

    # Parallelization
    # If None, the script will try to detect the assigned CPUs from the environment
    max_workers: Optional[int] = None
    # Optional safety valves for memory-aware worker clamping on HPC nodes.
    worker_memory_gb: Optional[float] = None
    worker_memory_reserve_gb: float = 8.0

    # Grid Points
    # Format: [[Teff, logg, Fe/H, microturb_str], ...]
    grid_points: List[Tuple] = field(default_factory=list)
    
    # External grid points file (CSV format)
    # If specified, grid_points will be loaded from this file instead
    # CSV should have columns: teff, logg, feh, t_value (or similar)
    # This is optimized for very large grids to avoid loading all points into memory
    grid_points_file: str = ""

    def __post_init__(self):
        self.project_root = os.path.abspath(_expand_path_text(self.project_root))
        self.output_mode = _normalize_output_mode(self.output_mode)
        try:
            self.resolution = float(self.resolution)
        except Exception as exc:
            raise ValueError(f"resolution must be numeric, got {self.resolution!r}") from exc
        if self.resolution <= 0:
            raise ValueError(f"resolution must be > 0, got {self.resolution!r}")
        if not isinstance(self.mu_sampling, dict):
            self.mu_sampling = {}
        self.atmosphere_selection = str(self.atmosphere_selection or "nearest").strip().lower()
        if self.atmosphere_selection not in ("nearest", "interpolate"):
            raise ValueError(
                f"atmosphere_selection must be 'nearest' or 'interpolate', got {self.atmosphere_selection!r}"
            )
        self.atmosphere_turb_label = f"{int(float(self.atmosphere_turb_label)):02d}"
        self.atmosphere_max_widen = int(self.atmosphere_max_widen)
        if self.atmosphere_max_widen < 0:
            raise ValueError(f"atmosphere_max_widen must be >= 0, got {self.atmosphere_max_widen!r}")
        self.atmosphere_spherical_below_logg = float(self.atmosphere_spherical_below_logg)
        self.atmosphere_max_snap = normalize_max_snap(self.atmosphere_max_snap)
        self.relative_abundances = _normalize_relative_abundances(self.relative_abundances)
        self.nlte_tau_tolerance_dex = float(self.nlte_tau_tolerance_dex)
        if not self.nlte_tau_tolerance_dex >= 0:
            raise ValueError(f"nlte.tau_tolerance_dex must be >= 0, got {self.nlte_tau_tolerance_dex!r}")
        # Intentionally no Intensity default of mode="random": the per-row
        # consumer chooses "nearest" when the row has a target mu, else "random".
        if self.worker_memory_gb not in (None, ""):
            self.worker_memory_gb = float(self.worker_memory_gb)
            if self.worker_memory_gb <= 0:
                raise ValueError(f"worker_memory_gb must be > 0, got {self.worker_memory_gb!r}")
        self.worker_memory_reserve_gb = float(self.worker_memory_reserve_gb)
        if self.worker_memory_reserve_gb < 0:
            raise ValueError(
                f"worker_memory_reserve_gb must be >= 0, got {self.worker_memory_reserve_gb!r}"
            )

        # Set derived paths if not provided
        if self.model_atmosphere_path:
            self.model_atmosphere_path = _resolve_path_from_base(
                self.model_atmosphere_path,
                base_dir=self.project_root,
            )
        else:
            # Prefer the common layout:
            #   input_files/model_atmospheres/1D/marcs_standard_comp/*.mod
            # but support older layouts with an extra nested marcs_standard_comp/
            candidate = os.path.join(
                self.project_root, "input_files", "model_atmospheres", "1D", "marcs_standard_comp"
            )
            nested = os.path.join(candidate, "marcs_standard_comp")
            self.model_atmosphere_path = nested if os.path.isdir(nested) else candidate
        if self.linelist_path:
            self.linelist_path = _resolve_path_from_base(self.linelist_path, base_dir=self.project_root)
        else:
            self.linelist_path = os.path.join(self.project_root, "input_files", "linelists")
        if self.linelist_files is None:
            # Default to the one we found or empty
            self.linelist_files = ["nlte_ges_linelist_jmg6may2025_I_II"]
        # Ensure NLTE info file has a default if NLTE is enabled
        if self.nlte:
            if self.nlte_info_file:
                self.nlte_info_file = _resolve_path_from_base(self.nlte_info_file, base_dir=self.project_root)
            else:
                self.nlte_info_file = os.path.join(self.project_root, "DATA", "SPECIES_LTE_NLTE.dat")
        default_run_root = os.path.join(self.project_root, "runs", "local-dev")
        if self.output_dir:
            self.output_dir = _resolve_path_from_base(self.output_dir, base_dir=self.project_root)
        else:
            self.output_dir = os.path.join(default_run_root, "outputs", "spectra")
        if self.log_dir:
            self.log_dir = _resolve_path_from_base(self.log_dir, base_dir=self.project_root)
        else:
            self.log_dir = os.path.join(default_run_root, "logs", "shards")
        if self.tmp_dir:
            self.tmp_dir = _resolve_path_from_base(self.tmp_dir, base_dir=self.project_root)
        else:
            self.tmp_dir = os.path.join(default_run_root, "tmp")

        # Set executable paths
        exec_dir = os.path.join(self.project_root, f"exec-{self.compiler}")
        self.babsma_path = _resolve_path_from_base(
            self.babsma_path or self.babsma_exec,
            base_dir=exec_dir,
        )
        self.bsyn_path = _resolve_path_from_base(
            self.bsyn_path or self.bsyn_exec,
            base_dir=exec_dir,
        )
        # Interpolator is usually in a separate directory
        self.interpol_path = _resolve_path_from_base(
            self.interpol_path or self.interpol_exec,
            base_dir=os.path.join(self.project_root, "interpolator"),
        )

        print("\n--- Turbospectrum Configuration ---")
        for key, value in dataclasses.asdict(self).items():
            print(f"{key}: {value}")
        print("-----------------------------------")



# =============================================================================
# LOGIC
# =============================================================================

def load_grid_points_from_csv(file_path: str, project_root: str = "") -> Iterator[Tuple]:
    """
    Load grid points from a CSV file in a memory-efficient way.
    
    Args:
        file_path: Path to CSV file (can be relative to project_root or absolute)
        project_root: Project root directory for resolving relative paths
        
    Yields:
        Tuples of (teff, logg, feh, t_value) for each grid point
        
    CSV Format:
        Expected columns: teff, logg, feh, and one of: turbvel, t_value, turbulence, microturb
        The CSV can have additional columns which will be ignored.
        Column matching is case-insensitive and flexible (e.g., 'feh' or 'fe_h' or 'metallicity').
    """
    # Resolve path
    if not os.path.isabs(file_path):
        if project_root:
            file_path = os.path.join(project_root, file_path)
        else:
            # Try relative to current working directory
            pass
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Grid points file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        
        # Try to find the right column names (case-insensitive, flexible)
        # Map internal names to possible CSV column names
        col_mapping = {}
        
        # Map each required field to possible column names
        field_mappings = {
            'teff': ['teff'],
            'logg': ['logg'],
            'feh': ['feh', 'fe_h', 'metallicity'],
            'turb': ['turbvel', 't_value', 'turbulence', 'microturb']
        }
        
        for internal_name, possible_names in field_mappings.items():
            found = False
            # Try exact match first (case-sensitive)
            for possible_name in possible_names:
                if possible_name in reader.fieldnames:
                    col_mapping[internal_name] = possible_name
                    found = True
                    break
            
            # Try case-insensitive match if not found
            if not found:
                for possible_name in possible_names:
                    for col in reader.fieldnames:
                        if col.lower() == possible_name.lower():
                            col_mapping[internal_name] = col
                            found = True
                            break
                    if found:
                        break
            
            if not found:
                raise ValueError(f"Required column for '{internal_name}' not found in CSV file. "
                               f"Tried: {possible_names}. Available columns: {reader.fieldnames}")
        
        for row in reader:
            try:
                teff = int(float(row[col_mapping['teff']]))
                logg = float(row[col_mapping['logg']])
                feh = float(row[col_mapping['feh']])
                t_value = str(row[col_mapping['turb']]).strip()
                
                # Format t_value to match expected format (e.g., "01", "02")
                # Remove leading zeros if needed, but keep as string
                if t_value.isdigit():
                    # Ensure it's zero-padded to 2 digits if it's a number
                    t_value = f"{int(t_value):02d}"
                
                yield (teff, logg, feh, t_value)
            except (ValueError, KeyError) as e:
                # Skip invalid rows but warn
                print(f"WARNING: Skipping invalid row in grid points file: {row}. Error: {e}")
                continue

def ensure_directories(config: TurbospectrumConfig):
    for path in [config.output_dir, config.log_dir, config.tmp_dir]:
        os.makedirs(path, exist_ok=True)
    # Also ensure opac dir exists
    opac_full_path = os.path.join(config.project_root, config.model_opac_dir)
    os.makedirs(opac_full_path, exist_ok=True)


def validate_runtime_environment(config: TurbospectrumConfig) -> None:
    """Fail fast when the Turbospectrum runtime is incomplete."""
    problems: List[str] = []

    required_execs = [
        ("babsma", getattr(config, "babsma_path", "")),
        ("bsyn", getattr(config, "bsyn_path", "")),
        ("interpolator", getattr(config, "interpol_path", "")),
    ]
    for label, path in required_execs:
        resolved = str(path or "").strip()
        if not resolved:
            problems.append(f"{label} executable path is empty")
            continue
        if not os.path.isfile(resolved):
            problems.append(f"{label} executable not found: {resolved}")
            continue
        if not os.access(resolved, os.X_OK):
            problems.append(f"{label} executable is not runnable: {resolved}")

    model_root = os.path.abspath(str(config.model_atmosphere_path or "").strip())
    if not model_root:
        problems.append("model_atmosphere_path is empty")
    elif not os.path.isdir(model_root):
        problems.append(f"model atmosphere directory not found: {model_root}")
    else:
        try:
            if not glob.glob(os.path.join(model_root, "*.mod")):
                problems.append(f"model atmosphere directory contains no .mod files: {model_root}")
        except OSError as exc:
            problems.append(f"could not inspect model atmosphere directory {model_root}: {exc}")

    if config.nlte and config.nlte_info_file:
        nlte_info = os.path.abspath(str(config.nlte_info_file))
        if not os.path.isfile(nlte_info):
            problems.append(f"NLTE info file not found: {nlte_info}")

    if problems:
        bullet_list = "\n".join(f"- {problem}" for problem in problems)
        raise FileNotFoundError(
            "Invalid Turbospectrum runtime configuration. "
            "Fix the missing binaries/data paths before rerunning:\n"
            f"{bullet_list}"
        )


def _parse_int_env(var_name: str) -> Optional[int]:
    """Parse integer-like environment variables robustly."""
    raw_value = os.environ.get(var_name)
    if not raw_value:
        return None

    match = re.search(r"\d+", raw_value)
    if match:
        try:
            return int(match.group())
        except ValueError:
            return None
    return None


def _parse_memory_limit(raw_value: Any, *, default_unit: str = "bytes") -> Optional[int]:
    """Parse scheduler/cgroup memory values into bytes."""
    if raw_value is None:
        return None

    text = str(raw_value).strip()
    if not text or text.lower() == "max":
        return None

    match = re.fullmatch(r"(?i)(\d+(?:\.\d+)?)([kmgtpe]?i?b?)?", text.replace(" ", ""))
    if not match:
        return None

    try:
        magnitude = float(match.group(1))
    except ValueError:
        return None

    unit = (match.group(2) or "").lower()
    if not unit:
        unit = {
            "bytes": "b",
            "kb": "kb",
            "mb": "mb",
            "gb": "gb",
        }.get(str(default_unit).lower(), "b")

    factors = {
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "ki": 1024,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "mi": 1024**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "gi": 1024**3,
        "gib": 1024**3,
        "t": 1024**4,
        "tb": 1024**4,
        "ti": 1024**4,
        "tib": 1024**4,
        "p": 1024**5,
        "pb": 1024**5,
        "pi": 1024**5,
        "pib": 1024**5,
        "e": 1024**6,
        "eb": 1024**6,
        "ei": 1024**6,
        "eib": 1024**6,
    }
    factor = factors.get(unit)
    if factor is None:
        return None
    return int(magnitude * factor)


def _detect_memory_limit_bytes(cpu_count: Optional[int]) -> Tuple[Optional[int], Optional[str]]:
    """Best-effort memory limit detection for scheduler-managed jobs."""
    env_specs = [
        ("PBS_RESOURCE_LIST_MEM", "bytes"),
        ("PBS_MEM", "bytes"),
        ("PBS_VMEM", "bytes"),
        ("SLURM_MEM_PER_NODE", "mb"),
    ]
    for env_name, default_unit in env_specs:
        parsed = _parse_memory_limit(os.environ.get(env_name), default_unit=default_unit)
        if parsed and parsed > 0:
            return parsed, env_name

    slurm_mem_per_cpu = _parse_memory_limit(os.environ.get("SLURM_MEM_PER_CPU"), default_unit="mb")
    if slurm_mem_per_cpu and slurm_mem_per_cpu > 0 and cpu_count and cpu_count > 0:
        return slurm_mem_per_cpu * int(cpu_count), "SLURM_MEM_PER_CPU"

    cgroup_candidates = (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    )
    for candidate in cgroup_candidates:
        try:
            with open(candidate, "r", encoding="utf-8") as handle:
                parsed = _parse_memory_limit(handle.read().strip(), default_unit="bytes")
        except OSError:
            continue
        if parsed and 0 < parsed < (1 << 60):
            return parsed, candidate

    return None, None


def _default_worker_memory_gb(config: TurbospectrumConfig) -> float:
    """Conservative per-worker memory heuristic for Turbospectrum runs."""
    output_mode = str(getattr(config, "output_mode", "Flux")).strip().lower()
    if output_mode == "intensity":
        return 6.0
    if bool(getattr(config, "nlte", False)):
        return 5.0
    return 4.0


def determine_worker_count(config: TurbospectrumConfig, requested_workers: Optional[int] = None) -> int:
    """Determine how many worker processes to spawn on HPC systems."""
    # Prefer explicit configuration
    requested = requested_workers if requested_workers and requested_workers > 0 else None
    configured = requested or (config.max_workers if config.max_workers and config.max_workers > 0 else None)

    # Respect SLURM, PBS, and similar schedulers
    scheduler_env_vars = [
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "PBS_NCPUS",
        "PBS_NP",
        "NSLOTS",
        "OMP_NUM_THREADS",
    ]
    env_value = None
    env_source = None
    for var in scheduler_env_vars:
        env_val = _parse_int_env(var)
        if env_val:
            env_value = env_val
            env_source = var
            break

    # Respect cgroup/affinity limits if present (common on HPC nodes)
    affinity_count = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_count = len(os.sched_getaffinity(0))
        except Exception:
            affinity_count = None

    # Fallback to Python's view of the system
    host_cpu_count = multiprocessing.cpu_count()

    # Start with the most specific value available
    worker_count = configured or env_value or host_cpu_count

    # Never exceed affinity limits
    if affinity_count:
        worker_count = min(worker_count, affinity_count)

    memory_limit_bytes, memory_source = _detect_memory_limit_bytes(
        affinity_count or env_value or host_cpu_count
    )
    worker_memory_gb = (
        float(config.worker_memory_gb)
        if getattr(config, "worker_memory_gb", None) not in (None, "")
        else _default_worker_memory_gb(config)
    )
    reserve_gb = max(0.0, float(getattr(config, "worker_memory_reserve_gb", 8.0)))
    memory_cap = None
    if memory_limit_bytes and worker_memory_gb > 0:
        usable_bytes = max(
            int(worker_memory_gb * (1024**3)),
            int(memory_limit_bytes - reserve_gb * (1024**3)),
        )
        per_worker_bytes = max(1, int(worker_memory_gb * (1024**3)))
        memory_cap = max(1, usable_bytes // per_worker_bytes)
        worker_count = min(worker_count, memory_cap)

    worker_count = max(1, worker_count)

    print("Parallelization setup:")
    if requested:
        print(f"  Requested workers={requested}")
    elif configured:
        print(f"  Using user-configured max_workers={configured}")
    if env_source:
        print(f"  Detected {env_value} CPUs from {env_source}")
    if affinity_count:
        print(f"  CPU affinity allows {affinity_count} workers")
    if memory_limit_bytes and memory_source:
        print(
            "  Detected memory limit "
            f"{memory_limit_bytes / (1024**3):.1f} GiB from {memory_source}"
        )
        if memory_cap is not None:
            print(
                "  Memory-aware cap allows "
                f"{memory_cap} workers "
                f"(reserve={reserve_gb:.1f} GiB, estimate={worker_memory_gb:.1f} GiB/worker)"
            )
    print(f"  Host reports {host_cpu_count} CPUs")
    print(f"  Spawning {worker_count} worker processes")

    return worker_count

def resolve_linelist_paths(linelist_path: str, linelist_files: Optional[List[str]]) -> List[str]:
    """Resolve linelist entries into absolute file paths.

    Supports explicit files, glob patterns (including ``**`` recursive),
    and bare directories which are expanded to all files recursively.
    """
    out: List[str] = []
    seen: set[str] = set()
    base_dir = str(linelist_path or "")

    def _collect_dir_files(directory: str) -> List[str]:
        """Recursively collect all non-hidden files in *directory*."""
        result: List[str] = []
        for root_dir, _dirs, files in os.walk(directory):
            # Skip hidden directories
            _dirs[:] = [d for d in _dirs if not d.startswith(".")]
            for fname in sorted(files):
                if not fname.startswith("."):
                    result.append(os.path.abspath(os.path.join(root_dir, fname)))
        return sorted(result)

    if isinstance(linelist_files, str):
        linelist_files = [linelist_files]
    for item in (linelist_files or []):
        raw = str(item).strip()
        if not raw:
            continue
        if raw.lower() == "auto":
            raise FileNotFoundError(
                'linelist_files "auto" is expanded by scripts/pipeline_from_config.py (or spectrum_api); '
                "this entry point needs explicit files (see python3 scripts/linelists.py --range LO HI)"
            )

        candidate = raw if os.path.isabs(raw) else os.path.abspath(os.path.join(base_dir, raw))
        # Only the entry itself is a pattern: the base directory is escaped, because PBS array
        # subjobs get directories such as /jobfs/123[0].gadi-pbs whose "[0]" glob would read as a
        # character class (no entry, even a plain filename, would then match).
        pattern = raw if os.path.isabs(raw) else os.path.join(glob.escape(os.path.abspath(base_dir)), raw)

        if glob.has_magic(raw):
            recursive = "**" in raw
            matches = sorted(
                os.path.abspath(path)
                for path in glob.glob(pattern, recursive=recursive)
            )
            paths = [path for path in matches if os.path.isfile(path)]
            if not paths:
                # Check if the non-glob prefix is a valid directory for a
                # better error message.
                prefix = candidate
                while glob.has_magic(prefix):
                    prefix = os.path.dirname(prefix)
                if prefix and not os.path.isdir(prefix):
                    raise FileNotFoundError(
                        f"linelist pattern {raw!r} matched no files "
                        f"(resolved directory {prefix!r} does not exist)"
                    )
                raise FileNotFoundError(f"linelist pattern {raw!r} matched no files")
        elif os.path.isdir(candidate):
            paths = _collect_dir_files(candidate)
            if not paths:
                raise FileNotFoundError(f"linelist directory {raw!r} contained no files")
        else:
            paths = [candidate]

        for path in paths:
            if path in seen:
                continue
            seen.add(path)
            out.append(path)

    return out


def validate_linelist_files(linelist_path: str, linelist_files: Optional[List[str]]) -> List[str]:
    """Resolve and sanity-check linelist files before launching synthesis."""
    try:
        resolved = resolve_linelist_paths(linelist_path, linelist_files)
    except FileNotFoundError as exc:
        raise LinelistValidationError(f"Invalid linelist configuration: {exc}") from exc

    if not resolved:
        raise LinelistValidationError(
            "Invalid linelist configuration: no linelist files were resolved from linelist_files"
        )

    issues: List[str] = []
    for path in resolved:
        if not os.path.exists(path):
            issues.append(f"{path}: file does not exist")
            continue
        if not os.path.isfile(path):
            issues.append(f"{path}: not a regular file")
            continue
        if not os.access(path, os.R_OK):
            issues.append(f"{path}: file is not readable")
            continue

        try:
            size_bytes = os.path.getsize(path)
        except OSError as exc:
            issues.append(f"{path}: could not read file metadata ({exc})")
            continue
        if size_bytes <= 0:
            issues.append(f"{path}: file is empty and appears corrupted")
            continue

        try:
            with open(path, "rb") as handle:
                sample = handle.read(4096)
        except OSError as exc:
            issues.append(f"{path}: could not read file contents ({exc})")
            continue

        if not sample:
            issues.append(f"{path}: file is empty and appears corrupted")
            continue
        if b"\x00" in sample:
            issues.append(f"{path}: file contains NUL bytes and appears corrupted")

    if issues:
        details = "\n".join(f" - {issue}" for issue in issues)
        raise LinelistValidationError(
            "Invalid linelist input. Fix linelist_path/linelist_files before rerunning:\n"
            f"{details}"
        )

    return resolved

def create_linelist_file(config: TurbospectrumConfig) -> str:
    """Creates a file containing the list of linelists to use."""
    # TS_LINELIST_ROOT: a node-local copy of the linelist directory (e.g. staged to $PBS_JOBFS by the
    # job script) that bsyn reads instead of config.linelist_path. Only the list handed to bsyn
    # changes; the config, its hash and the provenance checksums still refer to config.linelist_path.
    linelist_root = os.environ.get("TS_LINELIST_ROOT", "").strip() or config.linelist_path
    # Turbospectrum does not want quotes in the list file.
    content = "".join(f"{path}\n" for path in validate_linelist_files(linelist_root, config.linelist_files))
    # Name the file by its content and write it atomically: tmp_dir is often shared (the default
    # runs/local-dev/tmp, or one directory for all shards of a run), and a fixed "linelists.txt"
    # let one run overwrite another's list, or a bsyn call read a half-written file.
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    list_file_path = os.path.join(config.tmp_dir, f"linelists_{digest}.txt")
    if not os.path.isfile(list_file_path):
        os.makedirs(config.tmp_dir, exist_ok=True)
        tmp = f"{list_file_path}.tmp-{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(content)
        os.replace(tmp, list_file_path)
    return list_file_path

def standard_composition_alpha(feh) -> float:
    """[alpha/Fe] of the MARCS standard-composition grid for a given [Fe/H].

    The standard grid alpha-enhances subsolar models: 0.0 at [Fe/H] >= 0,
    ramping by +0.1 per -0.25 dex to +0.4 at [Fe/H] <= -1 (Gustafsson et al.
    2008). [O/Fe] follows alpha; [C/Fe] and [N/Fe] stay solar-scaled.
    """
    return min(0.4, max(0.0, -0.4 * float(feh)))


def get_model_filename(teff, logg, feh, turb_str):
    # Construct the model filename based on the convention
    # Example: p2500_g+3.0_m0.0_t01_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00.mod
    # The a/o fields carry the standard-composition alpha coupled to [Fe/H];
    # hardcoding a+0.00 would make every subsolar point miss its exact file.

    logg_str = f"{logg:+.1f}" # Note: +3.0 not +3.00
    feh_str = f"{feh:+.2f}"
    alpha_str = f"{standard_composition_alpha(feh):+.2f}"

    filename = f"p{teff}_g{logg_str}_m0.0_t{turb_str}_st_z{feh_str}_a{alpha_str}_c+0.00_n+0.00_o{alpha_str}_r+0.00_s+0.00.mod"
    return filename


# The MARCS standard-composition model atmosphere actually used for a synthesis
# encodes its intrinsic composition in the filename, e.g.
#   p2500_g+3.0_m0.0_t00_st_z-0.25_a+0.10_c+0.00_n+0.00_o+0.10_r+0.00_s+0.00.mod
# where z=[Fe/H], a=[alpha/Fe] (standard enhancement vs metallicity), and
# o=[O/Fe] follows alpha while c/n=[C,N/Fe] are solar-scaled. These are
# properties of the model *atmosphere* (the structure used), distinct from the
# requested synthesis abundances handed to bsyn. We record them per-row so the
# dataset captures which MARCS composition the lines were synthesised against.
_MARCS_COMP_KEYS = ("marcs_fe_h", "marcs_a_fe", "marcs_c_fe", "marcs_n_fe", "marcs_o_fe")

# Stellar parameters of the MARCS atmosphere actually used (the resolved model
# file, whether exact match or nearest-neighbour snap). Always reported per row so
# the dataset records the atmosphere the lines were synthesised against; for exact
# matches these equal the requested teff/logg/turb, for snapped rows they are the
# grid point the selection was clamped to. Distinct from the requested params in
# result["params"]. (marcs_turb is the microturbulence in km/s, from the t-label.)
# The atmosphere's [Fe/H] is reported by the composition column marcs_fe_h, so it
# is deliberately not duplicated here.
# marcs_interp is set only under atmosphere_selection="interpolate": 0 = a MARCS
# node file used as is, 1 = interpolated from the nearest bracket, 1 + k = from a
# bracket widened by k node steps. NaN otherwise (the merge drops all-NaN columns).
_MARCS_ATM_KEYS = ("marcs_teff", "marcs_logg", "marcs_turb", "marcs_interp", "nlte_lte_fallback")
# nlte_lte_fallback (stored with the atmosphere columns, as another per-row synthesis output): NaN without
# per-star NLTE departures; else a bitmask over the row's NLTE species in config order (nlte_ascii_departure_species),
# bit i set when species i had no departures for this star and was computed in LTE (missing_departures='lte').

_MARCS_MODEL_RE = re.compile(
    r"_z([+\-]\d+\.\d+)_a([+\-]\d+\.\d+)_c([+\-]\d+\.\d+)_n([+\-]\d+\.\d+)_o([+\-]\d+\.\d+)"
)

# Teff / logg / t-label / [Fe/H] prefix of a MARCS model filename, e.g.
# "p5000_g+4.0_m0.0_t01_st_z+0.00_...". Handles plane-parallel (p) and spherical (s).
_MARCS_ATM_RE = re.compile(
    r"[ps](\d+)_g([+\-]\d+\.\d+)_m[\d.]+_t(\d+)_st_z([+\-]\d+\.\d+)"
)


def parse_marcs_composition(model_path: str) -> Dict[str, float]:
    """Extract the MARCS atmosphere composition (z, a, c, n, o) from its filename.

    Returns a dict keyed by :data:`_MARCS_COMP_KEYS`. Values are NaN when the
    filename does not follow the standard MARCS naming convention (so callers
    can write a uniform float column without special-casing).
    """
    name = os.path.basename(str(model_path or ""))
    match = _MARCS_MODEL_RE.search(name)
    if not match:
        return {key: float("nan") for key in _MARCS_COMP_KEYS}
    z, a, c, n, o = (float(match.group(i)) for i in range(1, 6))
    return {
        "marcs_fe_h": z,
        "marcs_a_fe": a,
        "marcs_c_fe": c,
        "marcs_n_fe": n,
        "marcs_o_fe": o,
    }


_MAX_SNAP_AXES = {"teff": "marcs_teff", "logg": "marcs_logg", "feh": "marcs_fe_h"}


def normalize_max_snap(value: Any) -> Dict[str, float]:
    """Validate ``model_atmosphere.max_snap`` into {axis: non-negative float}."""
    if value in (None, "", {}):
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"model_atmosphere.max_snap must be a mapping like {{'feh': 0.1}}, got {value!r}")
    out: Dict[str, float] = {}
    for axis, limit in value.items():
        key = str(axis).strip().lower()
        if key.startswith("_"):
            continue
        if key not in _MAX_SNAP_AXES:
            raise ValueError(
                f"model_atmosphere.max_snap: unknown axis {axis!r} (use {sorted(_MAX_SNAP_AXES)})"
            )
        limit = float(limit)
        if not limit >= 0:
            raise ValueError(f"model_atmosphere.max_snap[{axis!r}] must be >= 0, got {limit!r}")
        out[key] = limit
    return out


def atmosphere_snap_violations(
    requested: Mapping[str, float], used: Mapping[str, float], max_snap: Mapping[str, float]
) -> List[str]:
    """Axes where the atmosphere used is further from the request than ``max_snap`` allows."""
    problems: List[str] = []
    for axis, limit in max_snap.items():
        got = used.get(_MAX_SNAP_AXES[axis])
        want = requested.get(axis)
        if got is None or want is None:
            continue
        got, want = float(got), float(want)
        if not math.isfinite(got):
            problems.append(f"{axis}: atmosphere value unknown")
            continue
        # Small epsilon: MARCS node values are exact in float32, requests may not be.
        if abs(got - want) > limit + 1e-6 * max(1.0, abs(want)):
            problems.append(f"{axis} {want:g} -> {got:g} (|d|={abs(got - want):g} > {limit:g})")
    return problems


def parse_marcs_atmosphere_params(model_path: str) -> Dict[str, float]:
    """Extract the MARCS atmosphere's teff/logg/turb from its filename.

    Returns a dict keyed by :data:`_MARCS_ATM_KEYS`. ``marcs_turb`` is the
    microturbulence in km/s decoded from the t-label (``t01`` -> 1.0). The
    atmosphere's [Fe/H] is reported separately by the composition column
    ``marcs_fe_h`` and so is not duplicated here. Values are NaN when the filename
    does not follow the standard MARCS naming convention, so callers can write a
    uniform float column without special-casing.
    """
    name = os.path.basename(str(model_path or ""))
    match = _MARCS_ATM_RE.search(name)
    if not match:
        return {key: float("nan") for key in _MARCS_ATM_KEYS}
    teff = float(match.group(1))
    logg = float(match.group(2))
    turb = float(match.group(3))  # t-label "01"/"02"/"05" -> 1.0/2.0/5.0 km/s
    return {
        "marcs_teff": teff,
        "marcs_logg": logg,
        "marcs_turb": turb,
        "marcs_interp": float("nan"),
    }


PERIODIC_TABLE = {
    "h": 1, "he": 2, "li": 3, "be": 4, "b": 5, "c": 6, "n": 7, "o": 8, "f": 9, "ne": 10,
    "na": 11, "mg": 12, "al": 13, "si": 14, "p": 15, "s": 16, "cl": 17, "ar": 18, "k": 19, "ca": 20,
    "sc": 21, "ti": 22, "v": 23, "cr": 24, "mn": 25, "fe": 26, "co": 27, "ni": 28, "cu": 29, "zn": 30,
    "ga": 31, "ge": 32, "as": 33, "se": 34, "br": 35, "kr": 36, "rb": 37, "sr": 38, "y": 39, "zr": 40,
    "nb": 41, "mo": 42, "tc": 43, "ru": 44, "rh": 45, "pd": 46, "ag": 47, "cd": 48, "in": 49, "sn": 50,
    "sb": 51, "te": 52, "i": 53, "xe": 54, "cs": 55, "ba": 56, "la": 57, "ce": 58, "pr": 59, "nd": 60,
    "pm": 61, "sm": 62, "eu": 63, "gd": 64, "tb": 65, "dy": 66, "ho": 67, "er": 68, "tm": 69, "yb": 70,
    "lu": 71, "hf": 72, "ta": 73, "w": 74, "re": 75, "os": 76, "ir": 77, "pt": 78, "au": 79, "hg": 80,
    "tl": 81, "pb": 82, "bi": 83, "po": 84, "at": 85, "rn": 86, "fr": 87, "ra": 88, "ac": 89, "th": 90,
    "pa": 91, "u": 92,
}

SPECIAL_ABUNDANCE_ALIASES = {
    "a": "a",
    "alpha": "a",
    "afe": "a",
    "alphafe": "a",
    "r": "r",
    "rfe": "r",
    "rprocess": "r",
    "rproc": "r",
    "s": "s",
    "sfe": "s",
    "sprocess": "s",
    "sproc": "s",
    "c": "c",
    "cfe": "c",
    "n": "n",
    "nfe": "n",
    "o": "o",
    "ofe": "o",
}

RESERVED_SYNTHESIS_KEYS = {
    "teff",
    "logg",
    "feh",
    "mu",
    "turb",
    "turbvel",
    "vmicro",
    "t_value",
    "microturb",
    "microturb_str",
    "lam_min",
    "lam_max",
    "lam_step",
    "output_mode",
    "calculation_mode",
    "mode",
    "grid_version",
    "row_index",
    "global_index",
    *NLTE_ASCII_CONTROL_KEYS,
}


def _normalize_abundance_key(raw_key: str) -> str:
    key = "".join(ch for ch in str(raw_key).strip().lower() if ch.isalnum())
    if not key:
        return ""
    if key in SPECIAL_ABUNDANCE_ALIASES:
        return SPECIAL_ABUNDANCE_ALIASES[key]
    if key.endswith("fe") and key[:-2] in PERIODIC_TABLE:
        return key[:-2]
    return key


def _format_abundance_value(raw_value: Any) -> str:
    try:
        return f"{float(raw_value):+0.2f}"
    except Exception:
        return str(raw_value).strip()


_SIGNED_FLOAT_RE = re.compile(r"^[+\-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _format_control_abundance_value(raw_value: Any) -> str:
    text = str(raw_value if raw_value is not None else "").strip()
    if text and _SIGNED_FLOAT_RE.fullmatch(text):
        return text if text.startswith(("+", "-")) else f"+{text}"
    return _format_abundance_value(raw_value)


_ATMOSPHERE_TURB_LABEL_RE = re.compile(r"_t(\d+)_st_")


@functools.lru_cache(maxsize=16)
def _scan_available_turb_labels(atmosphere_path: str) -> Tuple[str, ...]:
    if not atmosphere_path or not os.path.isdir(atmosphere_path):
        return ()
    labels = set()
    for entry in os.listdir(atmosphere_path):
        if not entry.endswith(".mod"):
            continue
        match = _ATMOSPHERE_TURB_LABEL_RE.search(entry)
        if match:
            labels.add(match.group(1))
    return tuple(sorted(labels, key=lambda x: (int(x), x)))


def _nearest_turb_label(vmicro: float, available_labels: Sequence[str]) -> Optional[str]:
    if not available_labels:
        return None
    try:
        target = float(vmicro)
    except (TypeError, ValueError):
        return None

    def sort_key(label: str) -> Tuple[float, int]:
        try:
            numeric = float(label)
        except ValueError:
            numeric = float("inf")
        return (abs(numeric - target), int(label) if label.lstrip("+-").isdigit() else 10**9)

    return min(available_labels, key=sort_key)


def _normalize_turbulence_id(raw_value: Any, default: str = "01") -> str:
    text = str(raw_value if raw_value is not None else "").strip()
    if not text:
        return default
    if text.isdigit():
        return f"{int(text):02d}"
    try:
        numeric = float(text)
    except Exception:
        return text
    if numeric.is_integer():
        return f"{int(numeric):02d}"
    return text


def _coerce_microturbulence_value(raw_value: Any, fallback: str) -> float:
    candidate = raw_value
    if candidate in (None, ""):
        candidate = fallback
    try:
        turb_val = float(str(candidate).strip())
        if turb_val > 10:
            turb_val = turb_val / 10.0
        return turb_val
    except Exception:
        return 1.0


def _collect_synthesis_abundances(params: Mapping[str, Any]) -> Dict[str, str]:
    abundances: Dict[str, str] = {}
    unsupported: List[str] = []
    for raw_key, raw_value in params.items():
        if raw_key in RESERVED_SYNTHESIS_KEYS:
            continue
        key = _normalize_abundance_key(str(raw_key))
        if not key:
            continue
        if key in {"a", "r", "s", "c", "n", "o"} or key in PERIODIC_TABLE:
            abundances[key] = _format_abundance_value(raw_value)
        else:
            unsupported.append(str(raw_key))
    if unsupported:
        raise ValueError(
            "Unsupported abundance column(s) for synthesis: "
            + ", ".join(sorted(unsupported))
        )
    return abundances


# Solar abundances (log eps, H = 12) of the elements the grid samples as [X/Fe]
# offsets, from the 'magg' table in source/makeabund.f (Magg et al. 2022). Used
# to turn those offsets into the ABSOLUTE values that bsyn's INDIVIDUAL
# ABUNDANCES block expects.
_MAGG_SOLAR_LOG_EPS = {"c": 8.56, "n": 7.98, "o": 8.77}
# Elements that bsyn's ALPHA/Fe keyword enhances (ielalpha in makeabund.f):
# O Ne Mg Si S Ar Ca Ti. An [O/Fe] offset is applied on top of that
# enhancement so that o = 0 reproduces bsyn's own default oxygen.
_ALPHA_ELEMENTS = {"o"}


def _normalize_relative_abundances(raw: Any) -> List[str]:
    """Validate turbospectrum.abundances.relative: element symbols other than Fe, C, N, O."""
    if raw in (None, "", []):
        return []
    if isinstance(raw, str):
        raw = [raw]
    out: List[str] = []
    for item in raw:
        key = str(item).strip().lower()
        if key not in PERIODIC_TABLE or key not in DEFAULT_SOLAR_ABUNDANCE:
            raise ValueError(f"turbospectrum.abundances.relative: {item!r} is not an element with a solar abundance")
        if key in {"fe", "h", "he"}:
            raise ValueError(f"turbospectrum.abundances.relative: {item!r} cannot be given as [X/Fe]")
        if key in {"c", "n", "o"}:
            continue  # always [X/Fe]
        if key not in out:
            out.append(key)
    return out


def _relative_to_absolute_abundance(key: str, offset: Any, feh: float, alpha: float) -> str:
    """[X/Fe] offset -> absolute log eps for the INDIVIDUAL ABUNDANCES block.

    A(X) = A(X)_sun(magg) + [Fe/H] + [X/Fe] (+ [alpha/Fe] for alpha elements).
    """
    value = _MAGG_SOLAR_LOG_EPS[key] + float(feh) + float(offset)
    if key in _ALPHA_ELEMENTS:
        value += float(alpha)
    return f"{value:+0.3f}"


def _build_abundance_controls(
    abundances: Mapping[str, Any],
    *,
    feh: Optional[float] = None,
    relative: Sequence[str] = (),
    already_absolute: Sequence[str] = (),
) -> Tuple[str, str, str, str]:
    """Translate the grid's abundance columns into the bsyn abundance inputs.

    ``a``, ``r`` and ``s`` are [alpha/Fe], [r/Fe] and [s/Fe] and go through the
    ALPHA/Fe, R-PROCESS and S-PROCESS keywords, which take offsets. ``c``, ``n``
    and ``o`` are [X/Fe] offsets in the grid but the INDIVIDUAL ABUNDANCES block
    they are written to takes *absolute* log eps values (makeabund.f replaces
    abund(iel) by the given number), so they are converted with
    :func:`_relative_to_absolute_abundance`; this needs ``feh``. Any other
    element key (e.g. ``fe`` for the Kochukhov grid) is passed through verbatim
    as an absolute abundance, as before.

    Element keys in ``relative`` are [X/Fe] too and become
    A_sun(magg) + [Fe/H] + [X/Fe] (no [alpha/Fe] added: it is the element's total),
    except those in ``already_absolute``, whose value an NLTE departure selection has
    already replaced by the absolute abundance it applied.

    Grids synthesised before 2026-10-12 wrote the raw c/n/o offsets into the
    block, i.e. A(C) = A(N) = A(O) ~ 0 (no C, N, O in the line synthesis).
    """
    normalized = {
        _normalize_abundance_key(name): _format_control_abundance_value(value)
        for name, value in abundances.items()
        if _normalize_abundance_key(name)
    }
    alpha = normalized.get("a", "+0.00")
    r_proc = normalized.get("r", "+0.00")
    s_proc = normalized.get("s", "+0.00")

    individual: Dict[str, str] = {}
    for key in ("c", "n", "o"):
        if key in normalized:
            if feh is None:
                raise ValueError(
                    f"abundance '{key}' is an [X/Fe] offset and needs feh to be converted to the "
                    "absolute value that bsyn's INDIVIDUAL ABUNDANCES block expects"
                )
            individual[key] = _relative_to_absolute_abundance(key, normalized[key], feh, alpha)
    relative_keys = {str(k).lower() for k in relative} - {str(k).lower() for k in already_absolute}
    for key, value in normalized.items():
        if key in {"a", "r", "s", "c", "n", "o"}:
            continue
        if key in relative_keys:
            if feh is None:
                raise ValueError(f"abundance '{key}' is an [X/Fe] value and needs feh")
            individual[key] = f"{DEFAULT_SOLAR_ABUNDANCE[key] + float(feh) + float(value):+0.3f}"
        elif key in PERIODIC_TABLE:
            individual[key] = value

    lines = [
        f"{PERIODIC_TABLE[key]:>3d}  {value}"
        for key, value in sorted(individual.items(), key=lambda item: PERIODIC_TABLE[item[0]])
    ]
    block = "\n".join(lines)
    if block:
        block += "\n"
    return alpha, r_proc, s_proc, block


def get_synthesis_stem(teff, logg, feh, turb_str, abundances: Optional[Mapping[str, Any]] = None):
    logg_str = f"{logg:+.1f}"
    feh_str = f"{feh:+.2f}"
    parts = [f"p{teff}", f"g{logg_str}", "m0.0", f"t{str(turb_str).strip()}", "st", f"z{feh_str}"]

    normalized = {
        _normalize_abundance_key(name): _format_abundance_value(value)
        for name, value in (abundances or {}).items()
        if _normalize_abundance_key(name)
    }
    legacy = {"a": "+0.00", "c": "+0.00", "n": "+0.00", "o": "+0.00", "r": "+0.00", "s": "+0.00"}
    legacy.update({key: value for key, value in normalized.items() if key in legacy})
    parts.extend(f"{key}{legacy[key]}" for key in ("a", "c", "n", "o", "r", "s"))
    parts.extend(f"{key}{normalized[key]}" for key in sorted(key for key in normalized if key not in legacy))
    return "_".join(parts)


def _filename_token(raw_value: Any) -> str:
    text = str(raw_value if raw_value is not None else "").strip()
    if not text:
        return ""
    cleaned = "".join(ch if ch.isalnum() or ch in {".", "+", "-"} else "-" for ch in text)
    return re.sub(r"-{2,}", "-", cleaned).strip("-")


_FORTRAN_PATH_MAX = 240


def _fit_stem_to_path_limits(
    stem: str,
    *,
    path_targets: Sequence[Tuple[str, str]],
    max_total_len: int = _FORTRAN_PATH_MAX,
) -> str:
    """Shorten a synthesis stem when Fortran-facing paths would overflow.

    Turbospectrum stores many path-like inputs in fixed-size `character*256`
    buffers. On long HPC scratch paths, an otherwise valid descriptive stem can
    overflow those buffers, causing silent truncation and missing output files.
    """
    normalized_targets = [
        (os.path.abspath(str(root)), str(suffix))
        for root, suffix in path_targets
    ]
    if all(len(os.path.join(root, f"{stem}{suffix}")) <= max_total_len for root, suffix in normalized_targets):
        return stem

    max_stem_len = min(
        max(24, max_total_len - len(root) - 1 - len(suffix))
        for root, suffix in normalized_targets
    )
    if len(stem) <= max_stem_len:
        return stem

    digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:12]
    room = max_stem_len - len(digest) - 2
    if room <= 0:
        shortened = digest[:max_stem_len]
    else:
        head = max(8, room // 2)
        tail = max(8, room - head)
        if head + tail > room:
            tail = max(0, room - head)
        shortened = f"{stem[:head]}_{digest}"
        if tail > 0:
            shortened += f"_{stem[-tail:]}"
        shortened = shortened[:max_stem_len]

    # Final guard in case a target root is even longer than anticipated.
    if all(len(os.path.join(root, f"{shortened}{suffix}")) <= max_total_len for root, suffix in normalized_targets):
        result = shortened
    else:
        result = digest[:max_stem_len]

    logging.getLogger("turbospectrum").warning(
        "Stem shortened for Fortran path limits (%d -> %d chars): '%s' -> '%s'",
        len(stem), len(result), stem, result,
    )
    return result


def _resolve_synthesis_request(
    params: Mapping[str, Any],
    *,
    atmosphere_turb_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    teff = int(params["teff"])
    logg = float(params["logg"])
    feh = float(params["feh"])
    model_turb_str = _normalize_turbulence_id(
        params.get("microturb_str")
        or params.get("t_value")
        or params.get("turb")
        or params.get("turbvel")
        or "01"
    )
    synthesis_turb_raw = params.get("turbvel")
    if synthesis_turb_raw in (None, ""):
        synthesis_turb_raw = params.get("microturb")
    if synthesis_turb_raw in (None, ""):
        synthesis_turb_raw = params.get("turbulence")
    if synthesis_turb_raw in (None, ""):
        synthesis_turb_raw = model_turb_str

    if atmosphere_turb_labels:
        vmicro_numeric = _coerce_microturbulence_value(synthesis_turb_raw, fallback=model_turb_str)
        nearest = _nearest_turb_label(vmicro_numeric, atmosphere_turb_labels)
        if nearest is not None:
            model_turb_str = nearest

    abundances = _collect_synthesis_abundances(params)
    return {
        "teff": teff,
        "logg": logg,
        "feh": feh,
        "model_turb_str": model_turb_str,
        "synthesis_turb_raw": synthesis_turb_raw,
        "abundances": abundances,
    }


def get_synthesis_output_stem_from_params(
    params: Mapping[str, Any],
    *,
    default_output_mode: str = "Flux",
    default_calculation_mode: str = "LTE",
    default_mode: str = "",
    atmosphere_turb_labels: Optional[Sequence[str]] = None,
) -> str:
    request = _resolve_synthesis_request(params, atmosphere_turb_labels=atmosphere_turb_labels)
    base_stem = get_synthesis_stem(
        request["teff"],
        request["logg"],
        request["feh"],
        request["model_turb_str"],
        request["abundances"],
    )

    output_mode = params.get("output_mode")
    output_mode_text = str(output_mode if output_mode not in (None, "") else default_output_mode).strip()
    calculation_mode = params.get("calculation_mode")
    calculation_mode_text = str(
        calculation_mode if calculation_mode not in (None, "") else default_calculation_mode
    ).strip()
    mode = params.get("mode")
    mode_text = str(mode if mode not in (None, "") else default_mode).strip()

    extras: List[str] = []
    synthesis_turb_id = _normalize_turbulence_id(request["synthesis_turb_raw"], default=request["model_turb_str"])
    if synthesis_turb_id != request["model_turb_str"]:
        extras.append(f"xi{synthesis_turb_id}")

    lam_min = params.get("lam_min")
    lam_max = params.get("lam_max")
    lam_step = params.get("lam_step")
    if lam_min not in (None, "") and lam_max not in (None, "") and lam_step not in (None, ""):
        extras.append(
            "wl"
            + _filename_token(
                f"{float(lam_min):g}-{float(lam_max):g}-{float(lam_step):g}"
            )
        )

    if output_mode_text:
        extras.append(f"out{_filename_token(output_mode_text.lower())}")
    if calculation_mode_text:
        extras.append(f"calc{_filename_token(calculation_mode_text.lower())}")
    if mode_text:
        extras.append(f"mode{_filename_token(mode_text.lower())}")

    target_mu = params.get("mu")
    if target_mu not in (None, ""):
        extras.append(f"mu{_filename_token(f'{float(target_mu):.6g}')}")

    if not extras:
        return base_stem
    return "_".join([base_stem, *extras])


def _resolve_nlte_ascii_runtime_info(
    *,
    params: Mapping[str, Any],
    config: TurbospectrumConfig,
    model_input_path: str,
    atm_bracket: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Pick each NLTE species' departure file for this row and write the species map.

    On a MARCS node (``atm_bracket`` None, or on a node) the departure file of that model is used. For an
    interpolated atmosphere the 8 bracket corners' departures are interpolated with the atmosphere's
    trilinear weights (:func:`interpolate_bracket_departures`).

    Returns None when the row has no NLTE ASCII selector. Otherwise a dict with
    ``nlte_info_file`` (the species map for bsyn) and ``species_info``, one dict
    per species in config order. For convenience the first species' fields are
    also at the top level (the one-species layout older callers read).
    """
    if not config.nlte:
        return None

    selectors = selectors_from_row(params)
    if not selectors:
        return None

    model_stem = os.path.splitext(os.path.basename(str(model_input_path)))[0]
    tmp_root = os.path.abspath(
        str(config.tmp_dir if config.tmp_dir else os.path.join(config.project_root, "tmp"))
    )
    species_info: List[Dict[str, Any]] = []
    overrides = []
    lte_species: List[str] = []
    # With atmosphere interpolation, departures always go through the bracket scheme; on a node the
    # "bracket" is that one model with weight 1, so the abundance is still interpolated.
    interpolated = atm_bracket is not None
    if interpolated and atm_bracket.get("node_path"):
        node = str(atm_bracket["node_path"])
        corner_paths = [node] * 8
        weights = [1.0] + [0.0] * 7
        corner_feh = [float(params["feh"])] * 8
        star = {"feh": float(params["feh"])}
        model_log_tau = read_marcs_log_tau5(node)
    elif interpolated:
        corner_paths = [str(p) for p in atm_bracket["paths"]]
        star = {"teff": float(params["teff"]), "logg": float(params["logg"]), "feh": float(params["feh"])}
        frac = {}
        for axis in ("teff", "logg", "feh"):
            lo, hi = (float(v) for v in atm_bracket[axis])
            frac[axis] = 0.0 if hi == lo else (star[axis] - lo) / (hi - lo)
        # Corner order of find_interpolation_bracket / interpol_modeles: Teff-major, then logg, then [Fe/H].
        weights, corner_feh = [], []
        for it in (0, 1):
            for ig in (0, 1):
                for iz in (0, 1):
                    weights.append((frac["teff"] if it else 1 - frac["teff"])
                                   * (frac["logg"] if ig else 1 - frac["logg"])
                                   * (frac["feh"] if iz else 1 - frac["feh"]))
                    corner_feh.append(float(atm_bracket["feh"][iz]))
        model_log_tau = read_interpolated_model_log_tau(str(model_input_path))
    if interpolated:
        corner_stems = [os.path.splitext(os.path.basename(p))[0] for p in corner_paths]
    for selector in selectors:
        target_abundance, abundance_column = resolve_absolute_abundance(params, selector)
        try:
            if interpolated:
                applied = round(float(target_abundance), 3)
                departure_for_bsyn, corners = interpolate_bracket_departures(
                    selector=selector,
                    corner_stems=corner_stems,
                    corner_feh=corner_feh,
                    weights=weights,
                    target_abundance=applied,
                    star_feh=star["feh"],
                    model_log_tau=model_log_tau,
                    output_root=tmp_root,
                    name=f"{selector.species}_{model_stem}"[:120],
                    corner_model_paths=corner_paths,
                    tau_tolerance_dex=config.nlte_tau_tolerance_dex,
                )
                overrides.append((selector, departure_for_bsyn))
                species_info.append({
                    "mode": "nlte",
                    "departure_file": departure_for_bsyn,
                    "target_abundance": float(target_abundance),
                    "matched_abundance": float(target_abundance),
                    "departure_file_abundance": applied,
                    "applied_abundance": applied,
                    "abundance_column": abundance_column,
                    "species": selector.species,
                    "model_stem": model_stem,
                    "tau_offset_dex": 0.0,
                    "tau_relabelled": False,
                    "abundance_relabelled": False,
                    "bracket_corners": corners,
                })
                continue
            selected_candidate = select_departure_file(
                directory=selector.directory,
                model_stem=model_stem,
                abundance=target_abundance,
                match=selector.match,
            )
            # a published grid can hold unconverged (NaN) models: a hole, never passed to bsyn
            require_finite_departures(selected_candidate.path, f"{selector.species} model {model_stem}")
            departure_for_bsyn, tau_offset_dex = align_departure_tau(
                selected_candidate.path,
                str(model_input_path),
                tolerance_dex=config.nlte_tau_tolerance_dex,
                output_root=tmp_root,
            )
            if departure_for_bsyn != selected_candidate.path:
                logging.getLogger("turbospectrum").warning(
                    "NLTE departures %s: depth scale differs from %s by up to %.1e dex; relabelled with the "
                    "model's log tau5 (turbospectrum.nlte.tau_tolerance_dex=%g)",
                    os.path.basename(selected_candidate.path), os.path.basename(str(model_input_path)),
                    tau_offset_dex, config.nlte_tau_tolerance_dex,
                )
            tau_relabelled = departure_for_bsyn != selected_candidate.path
            file_abundance = float(read_departure_file_abundance(selected_candidate.path))
            applied_abundance = file_abundance
            if selector.abundance_tolerance is not None:
                offset = abs(file_abundance - float(target_abundance))
                if offset > selector.abundance_tolerance + 1e-9:
                    raise ValueError(
                        f"{selector.species}: nearest departure file {os.path.basename(selected_candidate.path)} has "
                        f"A={file_abundance:+0.3f}, {offset:.3f} dex from the star's {float(target_abundance):+0.3f}, "
                        f"beyond abundance_tolerance={selector.abundance_tolerance:g}"
                    )
                # Rounded as bsyn is handed it ('+0.3f'), so the file label matches to 1e-4 dex.
                applied_abundance = round(float(target_abundance), 3)
                # bsyn insists the file's abundance equals the star's (to 1e-4 dex): hand it a copy that says so.
                departure_for_bsyn = relabel_departure_abundance(
                    departure_for_bsyn, applied_abundance, output_root=tmp_root
                )
            overrides.append((selector, departure_for_bsyn))
            species_info.append({
                "mode": "nlte",
                "departure_file": selected_candidate.path,
                "target_abundance": float(target_abundance),
                "matched_abundance": float(selected_candidate.abundance),
                "departure_file_abundance": file_abundance,
                "applied_abundance": applied_abundance,
                "abundance_column": abundance_column,
                "species": selector.species,
                "model_stem": model_stem,
                "tau_offset_dex": float(tau_offset_dex),
                "tau_relabelled": tau_relabelled,
                "abundance_relabelled": abs(applied_abundance - file_abundance) > 1e-6,
            })
        except (DeparturesNotFound, DeparturesOutOfRange) as exc:
            if selector.missing_departures != "lte":
                raise
            # A hole in the departure grid: this species is LTE for this star (flagged in nlte_lte_fallback).
            lte_species.append(selector.species)
            logging.getLogger("turbospectrum").warning("NLTE %s computed in LTE for this star: %s", selector.species, exc)
            species_info.append({
                "mode": "lte",
                "fallback_reason": str(exc),
                "departure_file": "",
                "target_abundance": float(target_abundance),
                "matched_abundance": float("nan"),
                "departure_file_abundance": float("nan"),
                "applied_abundance": float(target_abundance),
                "abundance_column": abundance_column,
                "species": selector.species,
                "model_stem": model_stem,
                "tau_offset_dex": float("nan"),
                "tau_relabelled": False,
                "abundance_relabelled": False,
            })

    base_nlte_info_file = os.path.abspath(
        str(
            config.nlte_info_file
            if config.nlte_info_file
            else os.path.join(config.project_root, "DATA", "SPECIES_LTE_NLTE.dat")
        )
    )
    runtime_nlte_info_file = materialize_nlte_info_with_departure_overrides(
        base_info_path=base_nlte_info_file,
        overrides=overrides,
        output_root=tmp_root,
        lte_species=lte_species,
    )
    lte_fallback = sum(1 << i for i, item in enumerate(species_info) if item["mode"] == "lte")
    return {**species_info[0], "nlte_info_file": runtime_nlte_info_file, "species_info": species_info,
            "lte_fallback": lte_fallback}


def _nlte_ascii_result_fields(info: Mapping[str, Any]) -> Dict[str, str]:
    """Per-row result metadata; several species are joined with ';' in config order."""
    items = info.get("species_info") or [info]

    def join(fn) -> str:
        return ";".join(fn(item) for item in items)

    return {
        "nlte_ascii_departure_file": join(lambda i: str(i["departure_file"])),
        "nlte_ascii_target_abundance": join(lambda i: f"{i['target_abundance']:+0.3f}"),
        "nlte_ascii_matched_abundance": join(lambda i: f"{i['matched_abundance']:+0.3f}"),
        "nlte_ascii_departure_file_abundance": join(lambda i: f"{i['departure_file_abundance']:+0.3f}"),
        "nlte_ascii_applied_abundance": join(lambda i: f"{i['applied_abundance']:+0.3f}"),
        "nlte_ascii_species": join(lambda i: str(i["species"])),
        "nlte_ascii_mode": join(lambda i: str(i.get("mode", "nlte"))),
        "nlte_ascii_abundance_column": join(lambda i: str(i["abundance_column"])),
        "nlte_ascii_tau_relabelled": join(lambda i: "1" if i.get("tau_relabelled") else "0"),
        "nlte_ascii_tau_offset_dex": join(lambda i: f"{i.get('tau_offset_dex', float('nan')):.2e}"),
    }

# Distance scales of the nearest-atmosphere snap, roughly matching common MARCS
# grid spacings; vmicro is deliberately down-weighted (2 km/s ~ 0.5 dex) because
# babsma applies the requested vmicro via XIFIX regardless of the atmosphere's
# t-label. Shared with scripts/filter_bad_snap_rows.py, which re-derives the
# correct snap for already-synthesised rows — keep in one place so they can't drift.
SNAP_SCALES = {"teff": 250.0, "logg": 0.5, "feh": 0.5, "vmicro": 2.0}

# Per-process cache of scanned model directories, keyed by absolute path. The
# atmosphere store is immutable during a run and each nearest-neighbour snap
# previously re-globbed and re-parsed the full directory (~15k files) per row.
# Read-only after first fill, so no state leaks across shards (each shard is a
# separate process with its own cache).
_MODEL_SCAN_CACHE: Dict[str, List[Dict[str, Any]]] = {}


class ModelInterpolator:
    def __init__(self, config: TurbospectrumConfig):
        self.config = config
        self.available_models = []
        self._scan_models()

    def _scan_models(self):
        """Scans the model directory and parses filenames."""
        path = os.path.abspath(str(self.config.model_atmosphere_path or ""))
        cached = _MODEL_SCAN_CACHE.get(path)
        if cached is not None:
            self.available_models = cached
            return

        files = glob.glob(os.path.join(path, "*.mod"))

        # Regex to parse filename
        # p2500_g+3.0_m0.0_t01_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00.mod
        # s5000_g+2.0_m1.0_t02_st_z-0.50_a+0.20_c+0.00_n+0.00_o+0.20_r+0.00_s+0.00.mod
        # Both geometries must be scanned: logg < 3.0 exists only as spherical
        # models, so a plane-parallel-only pool silently clamps giants to logg 3.0.
        regex = re.compile(r"([ps])(\d+)_g([+\-]\d+\.\d+)_m([\d.]+)_t(\d+)_st_z([+\-]\d+\.\d+)_a([+\-]\d+\.\d+)_.*\.mod")

        models = []
        for f in files:
            basename = os.path.basename(f)
            match = regex.match(basename)
            if match:
                models.append({
                    'geom': match.group(1),
                    'teff': int(match.group(2)),
                    'logg': float(match.group(3)),
                    'mass': float(match.group(4)),
                    'turb': match.group(5),
                    'feh': float(match.group(6)),
                    'alpha': float(match.group(7)),
                    'path': f,
                    'filename': basename
                })
        self.available_models = models
        _MODEL_SCAN_CACHE[path] = models

    def find_nearest_model(self, target_teff, target_logg, target_feh, target_turb):
        """
        Nearest-neighbor selection in (Teff, logg, [Fe/H], vmicro) space.

        The atmosphere's t-label enters the distance as a weak axis rather than
        a hard pre-filter: babsma applies the requested vmicro via XIFIX
        regardless of the atmosphere's t-label, so a t-label mismatch only
        perturbs the atmosphere structure (second-order), while a hard same-turb
        filter could snap into a sparse t-subset and silently absorb multi-dex
        Teff/logg/[Fe/H] errors. Ties prefer plane-parallel geometry (matching
        bsyn's plane-parallel transfer), then the mass closest to 1 Msun among
        spherical variants.
        """
        if not self.available_models:
            return None, f"No models found in {self.config.model_atmosphere_path}"

        try:
            target_vmicro = float(target_turb)
        except (TypeError, ValueError):
            target_vmicro = None

        teff_scale = SNAP_SCALES["teff"]
        logg_scale = SNAP_SCALES["logg"]
        feh_scale = SNAP_SCALES["feh"]
        vmicro_scale = SNAP_SCALES["vmicro"]

        def dist2(m):
            dt = (m["teff"] - target_teff) / teff_scale
            dg = (m["logg"] - target_logg) / logg_scale
            dz = (m["feh"] - target_feh) / feh_scale
            d = dt * dt + dg * dg + dz * dz
            if target_vmicro is not None:
                dv = (float(m["turb"]) - target_vmicro) / vmicro_scale
                d += dv * dv
            return d

        best = min(
            self.available_models,
            key=lambda m: (dist2(m), 0 if m["geom"] == "p" else 1, abs(m["mass"] - 1.0)),
        )

        notes = []
        if str(best["turb"]) != str(target_turb):
            notes.append(f"t={best['turb']} substituted for requested t={target_turb}")
        if best["geom"] == "s":
            notes.append(f"spherical geometry, mass={best['mass']:g} Msun")
        note_text = f" [{'; '.join(notes)}]" if notes else ""
        msg = (
            f"Nearest neighbor selected: {best['filename']} "
            f"(Teff={best['teff']}, logg={best['logg']}, FeH={best['feh']}, t={best['turb']})"
            f"{note_text}"
        )
        return best, msg

    def find_bracketing_models(self, target_teff, target_logg, target_feh, target_turb):
        """Finds the 8 bracketing models for interpolation."""
        # Filter by turbulence (must match). Bracket within a single geometry:
        # interpol_modeles expects a consistent set, so stick to plane-parallel.
        candidates = [
            m for m in self.available_models
            if m['turb'] == target_turb and m.get('geom', 'p') == 'p'
        ]

        if not candidates:
            return None, "No models found with matching turbulence"

        # Get unique grid points
        teffs = sorted(list(set(m['teff'] for m in candidates)))
        loggs = sorted(list(set(m['logg'] for m in candidates)))
        fehs = sorted(list(set(m['feh'] for m in candidates)))
        
        # Helper to find bracket
        def get_bracket(values, target):
            values = sorted(values)
            if len(values) == 1: return values[0], values[0]
            if target <= values[0]: return values[0], values[1]
            if target >= values[-1]: return values[-2], values[-1]
            for i in range(len(values)-1):
                if values[i] <= target < values[i+1]:
                    return values[i], values[i+1]
            return values[0], values[1] # Should not happen

        t1, t2 = get_bracket(teffs, target_teff)
        g1, g2 = get_bracket(loggs, target_logg)
        z1, z2 = get_bracket(fehs, target_feh)
        
        # Construct the 8 combinations
        # Order matters for interpol_modeles? 
        # The shell script does:
        # (t1, g1, z1), (t1, g1, z2), (t1, g2, z1), (t1, g2, z2)
        # (t2, g1, z1), (t2, g1, z2), (t2, g2, z1), (t2, g2, z2)
        
        brackets = []
        for t in [t1, t2]:
            for g in [g1, g2]:
                for z in [z1, z2]:
                    # Find the specific model file
                    match = next((m for m in candidates if m['teff'] == t and abs(m['logg'] - g) < 0.01 and abs(m['feh'] - z) < 0.01), None)
                    if not match:
                        return None, f"Missing grid point: Teff={t}, logg={g}, FeH={z}"
                    brackets.append(match['path'])
                    
        return brackets, None

    def interpolate(self, teff, logg, feh, turb_str, output_path):
        """Runs the interpolation."""
        brackets, error = self.find_bracketing_models(teff, logg, feh, turb_str)
        if not brackets:
            return False, error
            
        # Prepare input for interpol_modeles
        # Input format:
        # 'model1'
        # ...
        # 'model8'
        # 'output_model'
        # 'output_alt'
        # teff
        # logg
        # feh
        # .false.
        # .false.
        # ''
        
        input_str = ""
        for b in brackets:
            input_str += f"'{b}'\n"
            
        alt_path = os.path.join(self.config.tmp_dir, os.path.basename(output_path) + ".alt")
        
        input_str += f"'{output_path}'\n"
        input_str += f"'{alt_path}'\n"
        input_str += f"{teff}\n"
        input_str += f"{logg}\n"
        input_str += f"{feh}\n"
        input_str += ".false.\n" # optimize?
        input_str += ".false.\n" # some other flag?
        input_str += "''\n"
        
        try:
            process = subprocess.run(
                [self.config.interpol_path],
                input=input_str,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=self.config.project_root
            )
            if process.returncode != 0:
                return False, f"Interpolation failed:\n{process.stdout}"
        except Exception as e:
            return False, f"Interpolation execution error: {e}"

        return True, "Success"

    def _node_index(self, geom: str, turb_label: str) -> Dict[Tuple[int, float, float], str]:
        """(teff, logg, feh) -> path for one geometry/t-label subset.

        Spherical models are restricted to 1 Msun so the interpolated structure
        never mixes masses (interpol_modeles also rejects mixed geometries).
        """
        cache = self.__dict__.setdefault("_node_index_cache", {})
        if (geom, turb_label) not in cache:
            mass = 1.0 if geom == "s" else 0.0
            index = {
                (int(m["teff"]), round(float(m["logg"]), 2), round(float(m["feh"]), 2)): m["path"]
                for m in self.available_models
                if m["geom"] == geom and m["turb"] == turb_label and abs(m["mass"] - mass) < 1e-6
            }
            axes = tuple(sorted({k[i] for k in index}) for i in range(3))
            cache[(geom, turb_label)] = (index, axes)
        return cache[(geom, turb_label)][0]

    def _node_axes(self, geom: str, turb_label: str):
        """Sorted Teff, logg and [Fe/H] node values of :meth:`_node_index`."""
        self._node_index(geom, turb_label)
        return self._node_index_cache[(geom, turb_label)][1]

    def find_interpolation_bracket(
        self,
        teff: float,
        logg: float,
        feh: float,
        turb_label: str,
        *,
        spherical_below_logg: float = 3.0,
        max_widen: int = 1,
    ) -> Dict[str, Any]:
        """Choose the 8 MARCS models interpol_modeles interpolates between.

        The geometry follows logg (spherical 1 Msun below ``spherical_below_logg``,
        plane-parallel otherwise) and the t-label is fixed. On each axis the
        candidate pairs are nodes (lo, hi) with lo <= x <= hi; the adjacent pair
        is preferred, and a pair spanning k extra nodes costs k widening steps.
        The complete bracket (all 8 files present) with the fewest total
        widening steps, then the smallest node span, wins. Raises ValueError when
        the point lies outside the subset's node range (no extrapolation) or no
        bracket within ``max_widen`` steps is complete.

        Returns a dict with ``geom``, ``teff``/``logg``/``feh`` node pairs,
        ``paths`` (8 files, Teff-major then logg then [Fe/H], the order
        interpol_modeles expects), ``widen`` and, when the point sits exactly on a
        node, ``node_path`` (that file, used as is).
        """
        geom = "s" if logg < spherical_below_logg else "p"
        index = self._node_index(geom, turb_label)
        if not index:
            raise ValueError(f"no {geom}-geometry t{turb_label} models in {self.config.model_atmosphere_path}")
        eps = 1e-6
        on_node = all(abs(v - round(v, 2)) < eps for v in (teff, logg, feh))
        node_path = index.get((int(round(teff)), round(logg, 2), round(feh, 2))) if on_node else None
        if node_path is not None:
            return {"geom": geom, "paths": [], "widen": 0, "node_path": node_path,
                    "teff": (teff, teff), "logg": (logg, logg), "feh": (feh, feh)}

        def axis_pairs(nodes, x, scale):
            if x < nodes[0] - eps or x > nodes[-1] + eps:
                return []
            pairs = []
            for i in range(len(nodes)):
                for j in range(i + 1, min(len(nodes), i + 2 + max_widen)):
                    if nodes[i] <= x + eps and x - eps <= nodes[j]:
                        # The tightest pair containing x spans one gap (on a
                        # node, either neighbouring gap); each extra gap is a
                        # widening step.
                        pairs.append((nodes[i], nodes[j], j - i - 1, (nodes[j] - nodes[i]) / scale))
            return pairs

        t_nodes, g_nodes, z_nodes = self._node_axes(geom, turb_label)
        t_pairs = axis_pairs(t_nodes, teff, SNAP_SCALES["teff"])
        g_pairs = axis_pairs(g_nodes, logg, SNAP_SCALES["logg"])
        z_pairs = axis_pairs(z_nodes, feh, SNAP_SCALES["feh"])
        if not (t_pairs and g_pairs and z_pairs):
            raise ValueError(
                f"({teff}, {logg}, {feh}) is outside the {geom} t{turb_label} node range; no extrapolation"
            )

        best = None
        for tp in t_pairs:
            for gp in g_pairs:
                for zp in z_pairs:
                    widen = tp[2] + gp[2] + zp[2]
                    if widen > max_widen:
                        continue
                    cost = (widen, tp[3] + gp[3] + zp[3])
                    if best is not None and cost >= best[0]:
                        continue
                    paths = [index.get((t, g, z)) for t in tp[:2] for g in gp[:2] for z in zp[:2]]
                    if all(paths):
                        best = (cost, tp, gp, zp, paths)
        if best is None:
            raise ValueError(
                f"no complete {geom} t{turb_label} bracket for ({teff}, {logg}, {feh}) "
                f"within {max_widen} widening step(s)"
            )
        (widen, _), tp, gp, zp, paths = best
        return {"geom": geom, "paths": paths, "widen": int(widen), "node_path": None,
                "teff": tp[:2], "logg": gp[:2], "feh": zp[:2]}

    def interpolated_atmosphere(self, bracket: Mapping[str, Any], teff, logg, feh, out_dir: str) -> str:
        """Run interpol_modeles for ``bracket`` and return the model path.

        The output name is a pure function of the target and the bracket, so a
        valid file already on disk is reused (idempotent shards); it is written
        under a temporary name and renamed into place (atomic).

        interpol_modeles returns NaN for T, Pe and Pg at every depth when the
        target sits exactly on a bracket bound (seen for log g = 2.5 with a
        2.5-3.0 bracket); bsyn then fails with an empty spectrum. A model with
        NaN is therefore re-interpolated with the target moved inside the bracket
        by 1e-4 of its width (0.025 K, 5e-5 dex); models without NaN are never
        nudged, so rows that interpolate cleanly are unchanged.
        """
        out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        tag = hashlib.sha1("\n".join(bracket["paths"]).encode()).hexdigest()[:8]
        out_path = os.path.join(
            out_dir, f"{bracket['geom']}{float(teff):.1f}_g{float(logg):+.3f}_z{float(feh):+.3f}_{tag}.interp.mod"
        )
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0 and not interpolated_model_has_nan(out_path):
            return out_path
        target = {"teff": float(teff), "logg": float(logg), "feh": float(feh)}
        for nudge in (0.0, 1e-4):
            point = dict(target)
            for axis in point:
                lo, hi = (float(v) for v in bracket[axis])
                if hi > lo and nudge:
                    eps = nudge * (hi - lo)
                    point[axis] = min(max(point[axis], lo + eps), hi - eps)
            self._run_interpol(bracket, point, out_path, out_dir)
            if not interpolated_model_has_nan(out_path):
                return out_path
        os.remove(out_path)
        raise RuntimeError(f"interpol_modeles returned NaN for {target} even after nudging inside {bracket['paths'][0]} ...")

    def _run_interpol(self, bracket: Mapping[str, Any], point: Mapping[str, float], out_path: str, out_dir: str) -> None:
        tmp_path = f"{out_path}.{os.getpid()}.tmp"
        alt_path = f"{tmp_path}.alt"
        if len(tmp_path) > 250 or any(len(p) > 250 for p in bracket["paths"]):
            raise ValueError(f"path too long for interpol_modeles (character*256): {tmp_path}")
        stdin = "".join(f"'{p}'\n" for p in bracket["paths"])
        stdin += f"'{tmp_path}'\n'{alt_path}'\n{point['teff']}\n{point['logg']}\n{point['feh']}\n.false.\n.false.\n''\n"
        # interpol_modeles also writes 'modele.sm' into its working directory;
        # a private one keeps concurrent workers (and the repo) out of each other's way.
        work_dir = tempfile.mkdtemp(prefix="interpol.", dir=out_dir)
        try:
            proc = subprocess.run(
                [self.config.interpol_path], input=stdin, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=work_dir,
            )
            if proc.returncode != 0 or not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                raise RuntimeError(f"interpol_modeles failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}")
            os.replace(tmp_path, out_path)
        finally:
            for p in (tmp_path, alt_path):
                if os.path.exists(p):
                    os.remove(p)
            shutil.rmtree(work_dir, ignore_errors=True)


def interpolated_model_has_nan(path: str) -> bool:
    """True when an interpol_modeles model has a non-numeric value in its depth table."""
    with open(path) as fh:
        header = fh.readline().split()
        n = int(header[1])
        for _ in range(n):
            if "nan" in fh.readline().lower():
                return True
    return False

# bsyn allocates muoutp(30) in source/input.f, so at most 30 mu points may be
# requested per synthesis (see the COS(THETA)/MU-POINTS branch in input.f).
_MAX_MU_POINTS = 30


def _coerce_mu_points(values: Sequence[Any]) -> List[float]:
    """Validate explicit mu points for an Intensity synthesis.

    mu is the cosine of the limb angle, so it is physically confined to [0, 1].
    bsyn interpolates intensities to whatever mu values it is handed
    (source/bsyn.f), so the points below are computed *exactly* rather than
    snapped to the 12 Gauss-Radau defaults. Returns a de-duplicated, ascending
    list and raises on out-of-domain, non-finite, or over-count input.
    """
    mus: List[float] = []
    for raw in values:
        if raw in (None, ""):
            continue
        mu = float(raw)
        if not math.isfinite(mu):
            raise ValueError(f"mu points must all be finite; got {raw!r}")
        if mu < -1e-8 or mu > 1.0 + 1e-8:
            raise ValueError(
                f"mu points must lie in [0, 1] (cosine of the limb angle); got {mu}"
            )
        mus.append(min(1.0, max(0.0, mu)))
    # De-duplicate (deterministic ascending order) so a shared mu axis maps to a
    # single bsyn call and the count stays within the muoutp(30) limit.
    unique = sorted({round(m, 9) for m in mus})
    if len(unique) > _MAX_MU_POINTS:
        raise ValueError(
            f"{len(unique)} distinct mu points requested but bsyn supports at most "
            f"{_MAX_MU_POINTS} (muoutp(30) in source/input.f)"
        )
    return unique


def _write_mu_points_file(mus: Sequence[float], out_dir: str, stem: str) -> str:
    """Write a bsyn MU-POINTS file (line 1 = count, line 2 = mu values)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.mupoints.dat")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{len(mus)}\n")
        handle.write(", ".join(f"{float(m):.6f}" for m in mus) + "\n")
    return path


def run_single_synthesis(args):
    params, config = args
    atmosphere_turb_labels = _scan_available_turb_labels(
        str(getattr(config, "model_atmosphere_path", "") or "")
    )
    if isinstance(params, Mapping):
        request = _resolve_synthesis_request(
            params, atmosphere_turb_labels=atmosphere_turb_labels
        )
        teff = request["teff"]
        logg = request["logg"]
        feh = request["feh"]
        model_turb_str = request["model_turb_str"]
        synthesis_turb_raw = request["synthesis_turb_raw"]
        synthesis_abundances = request["abundances"]
        mode_value = params.get("mode")
    else:
        teff, logg, feh, model_turb_str = params
        teff = int(teff)
        logg = float(logg)
        feh = float(feh)
        model_turb_str = _normalize_turbulence_id(model_turb_str)
        synthesis_turb_raw = model_turb_str
        if atmosphere_turb_labels:
            vmicro_numeric = _coerce_microturbulence_value(
                synthesis_turb_raw, fallback=model_turb_str
            )
            nearest = _nearest_turb_label(vmicro_numeric, atmosphere_turb_labels)
            if nearest is not None:
                model_turb_str = nearest
        synthesis_abundances = {}
        mode_value = None

    interpolate_atmosphere = getattr(config, "atmosphere_selection", "nearest") == "interpolate"
    if interpolate_atmosphere:
        # Fixed atmosphere microturbulence; the requested vmicro only enters bsyn.
        model_turb_str = config.atmosphere_turb_label

    # Map turb_str to float for babsma input if needed
    turb_val = _coerce_microturbulence_value(synthesis_turb_raw, fallback=model_turb_str)

    model_file = get_model_filename(teff, logg, feh, model_turb_str)
    model_path = os.path.join(config.model_atmosphere_path, model_file)

    output_mode = _normalize_output_mode(getattr(config, "output_mode", "Flux"))
    calculation_mode = "NLTE" if config.nlte else "LTE"

    # Resolve the mu points bsyn should compute for Intensity output, so the
    # requested mu are synthesised exactly instead of being snapped to bsyn's
    # 12 Gauss-Radau defaults. Priority:
    #   1. config.mu_points_file -- caller already wrote the file (spectrum_api).
    #   2. mu_sampling["points"] -- a shared mu axis (regular grid); one bsyn call
    #      emits every column and is shared across the physical point's mu-rows,
    #      so the output stem stays mu-independent.
    #   3. params["mu"] -- a per-row mu (LHS / arbitrary); bsyn emits exactly that
    #      one value. The stem is otherwise mu-independent, so tag it to keep
    #      distinct mu for the same physical point from colliding on disk.
    explicit_mu_file = str(getattr(config, "mu_points_file", "") or "")
    requested_mu_points: Optional[List[float]] = None
    mu_stem_tag = ""
    if output_mode == "Intensity" and not explicit_mu_file:
        ms = getattr(config, "mu_sampling", {}) or {}
        shared_points = ms.get("points") if isinstance(ms, Mapping) else None
        if shared_points:
            requested_mu_points = _coerce_mu_points(shared_points)
        elif isinstance(params, Mapping) and params.get("mu") not in (None, ""):
            row_mu = float(params["mu"])
            requested_mu_points = _coerce_mu_points([row_mu])
            mu_stem_tag = f"_mu{row_mu:.4f}"

    base_name_raw = get_synthesis_output_stem_from_params(
        {
            "teff": teff,
            "logg": logg,
            "feh": feh,
            "t_value": model_turb_str,
            "turbvel": synthesis_turb_raw,
            "lam_min": config.lambda_min,
            "lam_max": config.lambda_max,
            "lam_step": config.lambda_step,
            "output_mode": output_mode,
            "calculation_mode": calculation_mode,
            "mode": mode_value,
            **synthesis_abundances,
        },
        default_output_mode=output_mode,
        default_calculation_mode=calculation_mode,
        atmosphere_turb_labels=atmosphere_turb_labels,
    ) + ("_ai" if interpolate_atmosphere else "") + mu_stem_tag
    # "_ai" keeps interpolated-atmosphere stems (and their shared COM/contopac
    # .opac files) apart from nearest-atmosphere runs at the same parameters.
    result_suffix = ".intensity.spec" if output_mode == "Intensity" else ".spec"
    opac_root = os.path.join(config.project_root, config.model_opac_dir)
    base_name = _fit_stem_to_path_limits(
        base_name_raw,
        path_targets=[
            (config.output_dir, result_suffix),
            (opac_root, ".opac"),
        ],
    )
    log_file = os.path.join(config.log_dir, f"{base_name}.log")
    opac_path = os.path.join(config.project_root, config.model_opac_dir, f"{base_name}.opac")
    is_intensity = output_mode == "Intensity"
    nlte_ascii_info: Optional[Dict[str, Any]] = None
    runtime_abundances: Dict[str, Any] = dict(synthesis_abundances)
    # Composition of the MARCS atmosphere actually used. Populated once the model
    # file is resolved (exact match or nearest-neighbour) below; stays NaN for
    # rows that return before resolution (e.g. skipped/already-existing outputs).
    marcs_composition: Dict[str, float] = {key: float("nan") for key in _MARCS_COMP_KEYS}
    # Stellar params (teff/logg/feh/turb) of the MARCS atmosphere actually used.
    # Populated alongside the composition once the model file is resolved (exact or
    # nearest); stays NaN for rows that return before resolution (e.g. skipped).
    marcs_atm: Dict[str, Any] = {key: float("nan") for key in _MARCS_ATM_KEYS}

    def build_result(status: str, message: str, *, output_path: str = "", log_path: str = ""):
        extra_params: Dict[str, Any] = {}
        if nlte_ascii_info is not None:
            extra_params.update(_nlte_ascii_result_fields(nlte_ascii_info))
        return {
            "base_name": base_name,
            "params": {
                "teff": teff,
                "logg": logg,
                "feh": feh,
                "turb": model_turb_str,
                "turbvel": synthesis_turb_raw,
                "abundances": dict(runtime_abundances),
                **extra_params,
            },
            **{key: marcs_composition[key] for key in _MARCS_COMP_KEYS},
            **{key: marcs_atm[key] for key in _MARCS_ATM_KEYS},
            "t_value": model_turb_str,
            "turbvel": str(synthesis_turb_raw) if synthesis_turb_raw is not None else "",
            "status": status,
            "message": message,
            "output_path": output_path,
            "log_path": log_path,
        }
    
    # If exact model doesn't exist, pick a nearest-neighbor MARCS atmosphere (no interpolation).
    model_input_path = model_path
    fallback_model_message = ""
    atm_bracket: Optional[Dict[str, Any]] = None
    if interpolate_atmosphere:
        model_lib = ModelInterpolator(config)
        try:
            atm_bracket = model_lib.find_interpolation_bracket(
                teff, logg, feh, model_turb_str,
                spherical_below_logg=config.atmosphere_spherical_below_logg,
                max_widen=config.atmosphere_max_widen,
            )
            model_input_path = atm_bracket["node_path"] or model_lib.interpolated_atmosphere(
                atm_bracket, teff, logg, feh, os.path.join(config.tmp_dir, "atmospheres")
            )
        except (ValueError, RuntimeError, OSError) as exc:
            return build_result("error", f"Atmosphere interpolation failed: {exc}")
    elif not os.path.exists(model_path):
        model_lib = ModelInterpolator(config)
        nearest, message = model_lib.find_nearest_model(teff, logg, feh, model_turb_str)
        if not nearest:
            return build_result("error", f"Model missing and nearest-neighbor selection failed: {message}")
        model_input_path = nearest["path"]
        fallback_model_message = message

    # Record the composition and stellar params of the MARCS atmosphere actually
    # used (the resolved model file, whether exact or nearest-neighbour) so they
    # travel with the row. For exact matches these equal the requested params; for
    # snapped rows they are the grid point the selection was clamped to.
    marcs_composition = parse_marcs_composition(model_input_path)
    marcs_atm = parse_marcs_atmosphere_params(model_input_path)
    if atm_bracket is not None:
        # The interpolated structure sits at the requested point. Its alpha is
        # the [Fe/H]-linear blend of the corner models' standard alpha (equal to
        # the standard ramp unless the bracket was widened across a kink).
        z_lo, z_hi = atm_bracket["feh"]
        w = 0.0 if z_hi == z_lo else (feh - z_lo) / (z_hi - z_lo)
        alpha = (1 - w) * standard_composition_alpha(z_lo) + w * standard_composition_alpha(z_hi)
        marcs_composition = {
            "marcs_fe_h": float(feh), "marcs_a_fe": alpha,
            "marcs_c_fe": 0.0, "marcs_n_fe": 0.0, "marcs_o_fe": alpha,
        }
        marcs_atm = {
            "marcs_teff": float(teff), "marcs_logg": float(logg),
            "marcs_turb": float(model_turb_str),
            "marcs_interp": 0.0 if atm_bracket["node_path"] else 1.0 + atm_bracket["widen"],
        }

    # Not an atmosphere property: filled in once the NLTE departures are resolved (NaN without them).
    marcs_atm.setdefault("nlte_lte_fallback", float("nan"))

    if config.atmosphere_max_snap and atm_bracket is None:
        snap_problems = atmosphere_snap_violations(
            {"teff": teff, "logg": logg, "feh": feh},
            {**marcs_atm, **marcs_composition},
            config.atmosphere_max_snap,
        )
        if snap_problems:
            return build_result(
                "error",
                "Nearest MARCS atmosphere is outside model_atmosphere.max_snap: "
                + "; ".join(snap_problems)
                + f" [{os.path.basename(model_input_path)}]",
            )

    # Check if output exists and skip if force is False. This runs after the
    # atmosphere is resolved so a reused spectrum (e.g. the other mu-rows of
    # a shared-mu Intensity point) still reports its MARCS columns.
    expected_outputs = []
    if is_intensity:
        expected_outputs.append(os.path.join(config.output_dir, f"{base_name}.intensity.spec"))
    else:
        expected_outputs.append(os.path.join(config.output_dir, f"{base_name}.spec"))

    if not config.force:
        all_exist = True
        for f in expected_outputs:
            if not os.path.exists(f):
                all_exist = False
                break
        if all_exist:
            return build_result(
                "skipped",
                "Output already exists",
                output_path=expected_outputs[0],
                log_path=log_file,
            )

    nlte_info_file_for_run = (
        os.path.abspath(str(config.nlte_info_file))
        if config.nlte_info_file
        else os.path.join(config.project_root, "DATA", "SPECIES_LTE_NLTE.dat")
    )
    if config.nlte and isinstance(params, Mapping):
        try:
            nlte_ascii_info = _resolve_nlte_ascii_runtime_info(
                params=params,
                config=config,
                model_input_path=model_input_path,
                atm_bracket=atm_bracket,
            )
        except Exception as exc:
            return build_result(
                "error",
                f"NLTE ASCII departure selection failed: {exc}",
                log_path=log_file,
            )
        if nlte_ascii_info is None and atm_bracket is not None and not atm_bracket.get("node_path"):
            return build_result(
                "error",
                "NLTE on an interpolated atmosphere needs per-star departures (nlte_ascii_departures); "
                "a fixed departure file belongs to one MARCS model",
                log_path=log_file,
            )
        if nlte_ascii_info is not None:
            nlte_info_file_for_run = str(nlte_ascii_info["nlte_info_file"])
            marcs_atm["nlte_lte_fallback"] = float(nlte_ascii_info.get("lte_fallback", 0))
            for item in nlte_ascii_info["species_info"]:
                if item.get("mode") == "lte":
                    continue  # bsyn's own abundance for it, as for any LTE species
                runtime_abundances[_normalize_abundance_key(item["species"])] = (
                    f"{item['applied_abundance']:+0.3f}"
                )
        elif nlte_info_file_for_run and os.path.isfile(nlte_info_file_for_run):
            # Guard against the Fortran path-concat bug when ASCII materialization
            # does not run: ensure the NLTE info file's path lines end with '/'.
            nlte_info_file_for_run = ensure_nlte_info_paths_slash_terminated(
                base_info_path=nlte_info_file_for_run,
                output_root=os.path.abspath(
                    str(config.tmp_dir)
                    if config.tmp_dir
                    else os.path.join(config.project_root, "tmp")
                ),
            )

    nlte_applied = [
        _normalize_abundance_key(item["species"])
        for item in (nlte_ascii_info or {}).get("species_info", [])
        if item.get("mode") != "lte"
    ]
    alpha_fe, r_proc, s_proc, individual_abundance_block = _build_abundance_controls(
        runtime_abundances, feh=feh,
        relative=getattr(config, "relative_abundances", None) or (),
        already_absolute=nlte_applied,
    )
    individual_abundance_count = len(
        [line for line in individual_abundance_block.splitlines() if line.strip()]
    )

    # Check if model is a standard MARCS model or interpolated
    is_marcs = True
    try:
        with open(model_input_path, 'r') as f:
            first_line = f.readline()
            if "INTERPOL" in first_line:
                is_marcs = False
    except:
        pass # Assume MARCS if read fails? Or fail later.

    marcs_flag = '.true.' if is_marcs else '.false.'

    with open(log_file, "w", encoding="utf-8") as log:
        log.write(f"Starting synthesis for {base_name}\n")
        if base_name != base_name_raw:
            log.write(
                "Shortened synthesis stem to satisfy Fortran path limits: "
                f"original={base_name_raw} shortened={base_name}\n"
            )
        if fallback_model_message:
            log.write(
                "WARNING: requested atmosphere model was not found; "
                f"requested={model_path} selected={model_input_path} "
                f"reason={fallback_model_message}\n"
            )
        if atm_bracket is not None:
            log.write(
                f"Atmosphere: {atm_bracket['geom']} t{model_turb_str} "
                f"teff={atm_bracket['teff']} logg={atm_bracket['logg']} feh={atm_bracket['feh']} "
                f"widen={atm_bracket['widen']} model={model_input_path} "
                f"corners={[os.path.basename(p) for p in atm_bracket['paths']]}\n"
            )
        for item in (nlte_ascii_info or {}).get("species_info", []):
            log.write(
                "NLTE ASCII departure override: "
                f"species={item['species']} "
                f"column={item['abundance_column']} "
                f"target_abundance={item['target_abundance']:+0.3f} "
                f"matched_abundance={item['matched_abundance']:+0.3f} "
                f"departure_file_abundance={item['departure_file_abundance']:+0.3f} "
                f"applied_abundance={runtime_abundances.get(_normalize_abundance_key(item['species']), '')} "
                f"model_stem={item['model_stem']} "
                f"file={item['departure_file']}\n"
            )
            for corner in item.get("bracket_corners", []):
                log.write(
                    f"  interpolated from corner {corner['model_stem']} weight={corner['weight']:.4f} "
                    f"A={corner['abundance']:+0.3f} files="
                    + ", ".join(f"{os.path.basename(p)}x{w:.3f}" for p, w in corner["files"]) + "\n"
                )
            abundance_delta = abs(float(item["applied_abundance"]) - float(item["target_abundance"]))
            if abundance_delta > 0.25:
                log.write(
                    "WARNING: NLTE ASCII override is using a distant abundance match; "
                    f"species={item['species']} delta={abundance_delta:+0.3f} "
                    f"target={item['target_abundance']:+0.3f} "
                    f"applied={item['applied_abundance']:+0.3f} "
                    "consider setting nlte_ascii_match='exact' to fail fast instead of silently using the nearest file.\n"
                )

        # ---------------------------------------------------------------------
        # Step 1: BABSMA (Continuous Opacity)
        # ---------------------------------------------------------------------
        babsma_input = f"""'LAMBDA_MIN:'  '{config.lambda_min}'
'LAMBDA_MAX:'  '{config.lambda_max}'
'LAMBDA_STEP:' '{config.lambda_step}'
'MODELINPUT:' '{model_input_path}'
'MARCS-FILE:' '{marcs_flag}'
'MODELOPAC:' '{opac_path}'
'ABUND_SOURCE:' 'magg'
'METALLICITY:'    '{feh}'
'ALPHA/Fe   :'    '{alpha_fe}'
'HELIUM     :'    '0.00'
'R-PROCESS  :'    '{r_proc}'
'S-PROCESS  :'    '{s_proc}'
'INDIVIDUAL ABUNDANCES:'   '{individual_abundance_count}'
{individual_abundance_block}'XIFIX:' 'T'
{turb_val}
"""
        log.write("\n--- BABSMA INPUT ---\n")
        log.write(babsma_input)
        log.write("\n--------------------\n")
        log.flush()
        
        try:
            process = subprocess.run(
                [config.babsma_path],
                input=babsma_input,
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=config.project_root # Run from root so relative paths in Fortran work if needed
            )
            log.write(
                f"\n--- BABSMA EXIT ---\nrc={process.returncode} opac_exists={os.path.exists(opac_path)} path={opac_path}\n"
            )
            log.write("-------------------\n")
            log.flush()
            if process.returncode != 0:
                return build_result(
                    "error",
                    _with_turbospectrum_log_context(
                        f"babsma failed (rc={process.returncode})",
                        log_file,
                    ),
                    output_path=expected_outputs[0],
                    log_path=log_file,
                )
            if not os.path.exists(opac_path):
                return build_result(
                    "error",
                    _with_turbospectrum_log_context(
                        f"babsma completed but produced no MODELOPAC: {opac_path} (len={len(opac_path)})",
                        log_file,
                    ),
                    output_path=opac_path,
                    log_path=log_file,
                )
        except Exception as e:
            log.flush()
            return build_result(
                "exception",
                _with_turbospectrum_log_context(f"babsma execution failed: {e}", log_file),
                log_path=log_file,
            )

        # ---------------------------------------------------------------------
        # Step 2: BSYN (Spectral Synthesis)
        # ---------------------------------------------------------------------
        
        # Determine synthesis mode.
        # For plane-parallel models, Turbospectrum outputs intensities for 12
        # standard mu angles in a single file, so we do not loop over angles.
        
        synthesis_runs = []
        if is_intensity:
            synthesis_runs.append({
                'mode': 'Intensity',
                'suffix': ".intensity"
            })
        else:
            # Default Flux calculation
            synthesis_runs.append({
                'mode': 'Flux',
                'suffix': ""
            })

        for run in synthesis_runs:
            mode_str = run['mode']
            suffix = run['suffix']

            current_result_file = os.path.join(config.output_dir, f"{base_name}{suffix}.spec")

            logging.getLogger("turbospectrum").info(
                "bsyn %s [%s]: lambda_min=%.4f lambda_max=%.4f lambda_step=%.6f",
                base_name, mode_str, config.lambda_min, config.lambda_max, config.lambda_step,
            )
            # NB: 'SPHERICAL:' consumes the next four numeric lines from stdin
            # (mihal/taum/ncore/diflog), so any extra directive must appear
            # before it. See source/input.f at the SPHERICAL branch.
            mu_points_line = ""
            if mode_str == "Intensity":
                mu_file = explicit_mu_file
                if not mu_file and requested_mu_points:
                    mu_tmp_dir = (
                        str(config.tmp_dir)
                        if config.tmp_dir
                        else os.path.join(config.project_root, "tmp")
                    )
                    mu_file = _write_mu_points_file(requested_mu_points, mu_tmp_dir, base_name)
                if mu_file:
                    mu_points_line = f"'MU-POINTS:' '{mu_file}'\n"
            bsyn_input = f"""'NLTE :'          '{'.true.' if config.nlte else '.false.'}'
'NLTEINFOFILE:'  '{nlte_info_file_for_run if config.nlte else (config.nlte_info_file if config.nlte_info_file else 'DATA/SPECIES_LTE_NLTE.dat')}'
'LAMBDA_MIN:'     '{config.lambda_min}'
'LAMBDA_MAX:'     '{config.lambda_max}'
'LAMBDA_STEP:'    '{config.lambda_step}'
'INTENSITY/FLUX:' '{mode_str}'
{mu_points_line}'MODELOPAC:' '{opac_path}'
'RESULTFILE :' '{current_result_file}'
'ABUND_SOURCE:'   'magg'
'METALLICITY:'    '{feh}'
'ALPHA/Fe   :'    '{alpha_fe}'
'HELIUM     :'    '0.00'
'R-PROCESS  :'    '{r_proc}'
'S-PROCESS  :'    '{s_proc}'
'INDIVIDUAL ABUNDANCES:'   '{individual_abundance_count}'
{individual_abundance_block}'ISOTOPES : ' '0'
'LIST_OF_LINELISTS:' '{config.linelist_file_path}'
'SPHERICAL:'  'F'
  30
  {float(config.resolution):.2f}
  15
  {turb_val:.2f}
"""
            log.write(f"\n--- BSYN INPUT ({mode_str}) ---\n")
            log.write(bsyn_input)
            log.write("\n------------------\n")
            log.flush()

            try:
                process = subprocess.run(
                    [config.bsyn_path],
                    input=bsyn_input,
                    text=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=config.project_root
                )
                log.write(
                    f"\n--- BSYN EXIT ({mode_str}) ---\n"
                    f"rc={process.returncode} result_exists={os.path.exists(current_result_file)} "
                    f"path={current_result_file}\n"
                )
                log.write("---------------------------\n")
                log.flush()
                if process.returncode != 0:
                    return build_result(
                        "error",
                        _with_turbospectrum_log_context(
                            f"bsyn failed ({mode_str}, rc={process.returncode})",
                            log_file,
                        ),
                        output_path=current_result_file,
                        log_path=log_file,
                    )
                if not os.path.exists(current_result_file):
                    return build_result(
                        "error",
                        _with_turbospectrum_log_context(
                            f"bsyn completed but produced no RESULTFILE: {current_result_file} (len={len(current_result_file)})",
                            log_file,
                        ),
                        output_path=current_result_file,
                        log_path=log_file,
                    )
            except Exception as e:
                log.flush()
                return build_result(
                    "exception",
                    _with_turbospectrum_log_context(f"bsyn execution failed: {e}", log_file),
                    log_path=log_file,
                )

    return build_result(
        "success",
        "Synthesis complete",
        output_path=expected_outputs[0],
        log_path=log_file,
    )

def run_grid(config: TurbospectrumConfig, grid_points: List[Tuple]):
    """
    Runs the Turbospectrum synthesis for a given configuration and list of grid points.
    """
    ensure_directories(config)
    
    # Create the linelist file once
    config.linelist_file_path = create_linelist_file(config)
    
    print(f"Running Turbospectrum in {config.project_root}")
    print(f"Output directory: {config.output_dir}")
    print(f"Number of grid points: {len(grid_points)}")
    
    # Prepare arguments for parallel execution
    # We pass config to each worker
    tasks = [(point, config) for point in grid_points]
    
    # Determine number of CPUs, respecting HPC scheduler assignments
    num_cpus = determine_worker_count(config)
    
    start_time = time.time()
    
    with multiprocessing.Pool(processes=num_cpus) as pool:
        results = pool.map(run_single_synthesis, tasks)
        
    end_time = time.time()

    # Report results
    print("\n--- Summary ---")
    status_counts = Counter(res["status"] for res in results)
    summary_lines = []

    for res in results:
        params = res["params"]
        line = (
            f"{res['status'].upper():<9} {res['base_name']} "
            f"(Teff={params['teff']}, logg={params['logg']}, FeH={params['feh']}, turb={params['turb']}): "
            f"{res['message']}"
        )
        print(line)
        summary_lines.append(line)

    print(f"\nCompleted {status_counts.get('success', 0)}/{len(grid_points)} calculations in {end_time - start_time:.2f} seconds.")

    summary_header = [
        f"Turbospectrum synthesis summary - {datetime.now().isoformat()}",
        f"Total grid points: {len(grid_points)}",
        "Status counts: " + ", ".join(
            f"{status}={count}" for status, count in sorted(status_counts.items())
        ),
        "",
    ]

    summary_path = os.path.join(config.log_dir, f"synthesis_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    with open(summary_path, "w") as summary_file:
        summary_file.write("\n".join(summary_header + summary_lines))

    print(f"Summary log written to {summary_path}")

def main():
    import argparse as _ap

    # Detect project root (assuming this script is in scripts/ or root)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir

    parser = _ap.ArgumentParser(
        description="Run Turbospectrum spectral synthesis over a grid of stellar parameters.",
    )
    parser.add_argument("config", nargs="?", default=None, help="Path to JSON config file")
    parser.add_argument("--force", action="store_true", help="Re-run even if output already exists")
    parser.add_argument("--output-dir", default=None, help="Override output directory for spectra")
    parser.add_argument("--log-dir", default=None, help="Override log directory")
    parser.add_argument("--tmp-dir", default=None, help="Override temporary directory")
    parser.add_argument("--compiler", default=None, choices=["gf", "intel", "ifx"], help="Compiler variant")
    parser.add_argument("--nlte", action="store_true", default=None, help="Enable NLTE mode")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers (max_workers)")
    cli = parser.parse_args()

    # Load configuration from JSON file if provided
    if cli.config is not None:
        with open(cli.config, 'r') as f:
            cfg_data = json.load(f)
        cfg_data = _normalize_config_dict(cfg_data, default_project_root=project_root)
        accepted_fields = {fld.name for fld in dataclasses.fields(TurbospectrumConfig)}
        cfg_data = {k: v for k, v in cfg_data.items() if k in accepted_fields}
        if 'project_root' not in cfg_data:
            cfg_data['project_root'] = project_root
        config = TurbospectrumConfig(**cfg_data)
    else:
        config = TurbospectrumConfig(project_root=project_root)

    # CLI overrides take precedence over config file
    if cli.force:
        config.force = True
    if cli.output_dir is not None:
        config.output_dir = os.path.abspath(cli.output_dir)
    if cli.log_dir is not None:
        config.log_dir = os.path.abspath(cli.log_dir)
    if cli.tmp_dir is not None:
        config.tmp_dir = os.path.abspath(cli.tmp_dir)
    if cli.compiler is not None:
        config.compiler = cli.compiler
    if cli.nlte is True:
        config.nlte = True
    if cli.workers is not None:
        config.max_workers = cli.workers
    
    # Load grid points from external file if specified
    if config.grid_points_file:
        print(f"Loading grid points from file: {config.grid_points_file}")
        grid_points = list(load_grid_points_from_csv(config.grid_points_file, config.project_root))
        print(f"Loaded {len(grid_points)} grid points from file")
    else:
        grid_points = config.grid_points
    
    # Example: enable intensity calculation
    # config.output_mode = "Intensity"
    # config.mu_angles = [1.0, 0.8, 0.6, 0.4, 0.2]
    
    try:
        run_grid(config, grid_points)
    except LinelistValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

if __name__ == "__main__":
    main()
