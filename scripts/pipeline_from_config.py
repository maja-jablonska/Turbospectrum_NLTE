#!/usr/bin/env python3
"""One-command pipeline: generate grid (CSV/Zarr) + synthesize spectra (Zarr).

This script is intentionally simple glue around:
- `scripts/generate_grid.py` (grid generation, LHS / regular / rerun_csv)
- `scripts/run_turbospectrum_shard.py` (the one synthesis engine)
- `scripts/merge_spectra_shards.py` (``--synthesis-mode full`` = one shard + merge)

It exists to avoid managing separate config files for grid sampling vs synthesis.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, Mapping, Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))


def _abs_from(base_dir: str, maybe_relative: str | None) -> str | None:
    if not maybe_relative:
        return None
    return maybe_relative if os.path.isabs(maybe_relative) else os.path.abspath(os.path.join(base_dir, maybe_relative))


def _abs_output_from(run_root: str, cfg_dir: str, maybe_relative: str | None) -> str | None:
    """Resolve an output path.

    Absolute paths are returned as-is.  Dot-relative paths (../../...) resolve
    from *cfg_dir* (the directory that contains the config file).  Bare relative
    paths (outputs/...) resolve from *run_root* so that configs can use short
    names like ``outputs/grids/grid.zarr`` and have them land under the run root.
    """
    if not maybe_relative:
        return None
    if os.path.isabs(maybe_relative):
        return maybe_relative
    if not maybe_relative.startswith((".", "..")):
        return os.path.abspath(os.path.join(run_root, maybe_relative)) if run_root else os.path.abspath(os.path.join(cfg_dir, maybe_relative))
    return os.path.abspath(os.path.join(cfg_dir, maybe_relative))


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _strip_private_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    return obj


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


def _normalize_synthesis_overrides(overrides: Mapping[str, Any], cfg_dir: str) -> Dict[str, Any]:
    normalized = copy.deepcopy(dict(overrides))

    project_root = normalized.get("project_root")
    if isinstance(project_root, str) and project_root.strip():
        normalized["project_root"] = _abs_from(cfg_dir, project_root)

    paths = normalized.get("paths")
    if isinstance(paths, dict):
        for key in ("model_atmosphere_path", "linelist_path", "output_dir", "log_dir", "tmp_dir"):
            value = paths.get(key)
            if isinstance(value, str) and value.strip():
                paths[key] = _abs_from(cfg_dir, value)
        paths_nlte = paths.get("nlte")
        if isinstance(paths_nlte, dict):
            for key in ("nlte_info_file", "model_atom_file", "departure_file"):
                value = paths_nlte.get(key)
                if isinstance(value, str) and value.strip():
                    paths_nlte[key] = _abs_from(cfg_dir, value)

    nlte = normalized.get("nlte")
    if isinstance(nlte, dict):
        for key in ("nlte_info_file", "model_atom_file", "departure_file"):
            value = nlte.get(key)
            if isinstance(value, str) and value.strip():
                nlte[key] = _abs_from(cfg_dir, value)

    return normalized


def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


# Standard output layout under a run root. Configs only need to set
# outputs.run_root; these relative templates are applied when a key is omitted,
# so every pipeline config no longer repeats the same boilerplate. Explicit
# values in the config always win.
_DEFAULT_OUTPUT_PATHS = {
    "grid_csv": "outputs/grids/parameter_grid.csv",
    "grid_zarr": "outputs/grids/parameter_grid.zarr",
    "grid_index_parquet": "outputs/grids/index.parquet",
    "spectra_zarr": "outputs/zarr/synthesized_spectra.zarr",
    "spectra_shard_template": "outputs/shards/spectra_shard_{shard_index}.zarr",
}


def _resolve_outputs(pipeline_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the outputs block with default path templates filled in."""
    outputs = dict(pipeline_cfg.get("outputs") or {})
    for key, default in _DEFAULT_OUTPUT_PATHS.items():
        if not outputs.get(key):
            outputs[key] = default
    return outputs


def _generate_grid(pipeline_cfg: Mapping[str, Any], config_dir: str) -> Dict[str, str]:
    """Generate grid outputs and return resolved paths."""
    grid_cfg = dict(pipeline_cfg.get("grid") or {})
    outputs = _resolve_outputs(pipeline_cfg)

    top_nlte_ascii = pipeline_cfg.get("nlte_ascii_departures")
    if isinstance(top_nlte_ascii, Mapping) and "nlte_ascii_departures" not in grid_cfg:
        grid_cfg["nlte_ascii_departures"] = dict(top_nlte_ascii)
    elif isinstance(top_nlte_ascii, list) and "nlte_ascii_departures" not in grid_cfg:
        grid_cfg["nlte_ascii_departures"] = [dict(item) for item in top_nlte_ascii]
    grid_synthesis = dict(grid_cfg.get("synthesis") or {})
    ts_synthesis = dict(((pipeline_cfg.get("turbospectrum") or {}).get("synthesis_parameters")) or {})
    ts_mu_sampling = ts_synthesis.get("mu_sampling") or {}
    if (
        isinstance(ts_mu_sampling, Mapping)
        and str(grid_synthesis.get("output_mode", "Flux")).strip().lower() == "intensity"
        and str(ts_mu_sampling.get("mode", "none")).strip().lower() in {"nearest", "target", "exact"}
    ):
        grid_synthesis["mu_sampling"] = dict(ts_mu_sampling)
        grid_cfg["synthesis"] = grid_synthesis

    # snap_prefilter predicts each row's atmosphere snap; hand it the same
    # atmosphere store synthesis will use when the config sets one explicitly
    # (an empty path auto-locates identically on both sides).
    snap_prefilter = grid_cfg.get("snap_prefilter")
    if isinstance(snap_prefilter, Mapping) and not snap_prefilter.get("atmosphere_path"):
        ts_paths = dict(((pipeline_cfg.get("turbospectrum") or {}).get("paths")) or {})
        atmosphere_path = str(ts_paths.get("model_atmosphere_path") or "").strip()
        if atmosphere_path:
            grid_cfg["snap_prefilter"] = {
                **snap_prefilter,
                "atmosphere_path": _abs_from(config_dir, atmosphere_path),
            }

    # Interpolated atmospheres: the grid drops rows without a complete bracket
    # using the same selection settings synthesis will use.
    ts_cfg = pipeline_cfg.get("turbospectrum") or {}
    atm_cfg = dict(ts_cfg.get("model_atmosphere") or {})
    if str(atm_cfg.get("selection", "nearest")).strip().lower() == "interpolate":
        if "bracket_prefilter" in grid_cfg:
            raise ValueError(
                "grid.bracket_prefilter is derived from turbospectrum.model_atmosphere; do not set it by hand"
            )
        atmosphere_path = str(((ts_cfg.get("paths") or {}).get("model_atmosphere_path")) or "").strip()
        grid_cfg["bracket_prefilter"] = {
            "atmosphere_path": _abs_from(config_dir, atmosphere_path) if atmosphere_path else "",
            **{key: atm_cfg[key] for key in ("turb_label", "max_widen", "spherical_below_logg") if key in atm_cfg},
        }

    run_root = _abs_from(config_dir, outputs.get("run_root")) or ""
    grid_csv = _abs_output_from(run_root, config_dir, outputs.get("grid_csv"))
    grid_zarr = _abs_output_from(run_root, config_dir, outputs.get("grid_zarr"))
    grid_index_parquet = _abs_output_from(run_root, config_dir, outputs.get("grid_index_parquet"))
    if not grid_zarr:
        raise ValueError("outputs.grid_zarr is required")

    # Back-compat with generate_grid.py ML config format.
    if grid_csv:
        grid_cfg["output_csv"] = os.path.relpath(grid_csv, start=config_dir) if not os.path.isabs(outputs.get("grid_csv", "")) else grid_csv
    grid_cfg.setdefault("zarr", {})
    if isinstance(grid_cfg["zarr"], dict):
        grid_cfg["zarr"]["path"] = os.path.relpath(grid_zarr, start=config_dir) if not os.path.isabs(outputs.get("grid_zarr", "")) else grid_zarr

    # Import and run the existing implementation directly.
    sys.path.insert(0, SCRIPT_DIR)
    import generate_grid as gg  # type: ignore
    if not grid_index_parquet:
        grid_index_parquet = gg._default_index_parquet_path(  # type: ignore[attr-defined]
            grid_zarr_path=grid_zarr,
            grid_csv_path=grid_csv,
        )

    seed = grid_cfg.get("seed")
    rng = np.random.default_rng(seed)
    columns = gg.resolve_grid_columns(grid_cfg, rng=rng, base_dir=config_dir)  # type: ignore[attr-defined]

    grid_io = gg.resolve_grid_io(grid_cfg)  # type: ignore[attr-defined]
    if grid_csv:
        csv_abs = _abs_output_from(run_root, config_dir, outputs.get("grid_csv"))  # recompute to be safe
        written = gg._write_csv_outputs(  # type: ignore[attr-defined]
            columns,
            csv_abs,
            compression=grid_io["csv_compression"],
            level=grid_io["csv_compression_level"],
        )
        # Keep stdout noise low but informative.
        print(f"Wrote grid CSV: {written[0]}")
        if len(written) > 1:
            print(f"Wrote compressed CSV: {written[1]}")

    # Index first: the grid zarr appearing is the "grid ready" signal.
    gg._write_index_parquet_from_columns(columns, grid_index_parquet)  # type: ignore[attr-defined]
    gg._write_zarr_from_columns(  # type: ignore[attr-defined]
        columns, grid_zarr,
        chunks=grid_io["zarr_chunks"], compressor_cfg=grid_io["zarr_compressor"],
    )
    print(f"Wrote grid Zarr: {grid_zarr}")
    print(f"Wrote grid parameter index: {grid_index_parquet}")

    return {
        "grid_csv": grid_csv or "",
        "grid_zarr": grid_zarr,
        "grid_index_parquet": grid_index_parquet,
    }


# bsyn accepts at most 30 MU-POINTS per synthesis (muoutp(30) in source/input.f).
_MAX_BSYN_MU_POINTS = 30


def _shared_mu_points(grid_zarr: Optional[str]) -> Optional[list[float]]:
    """Distinct mu values of an Intensity grid, if few enough for one bsyn call.

    With these as mu_sampling.points every row of a physical point shares one
    .intensity.spec (one bsyn call instead of one per mu row); each row still
    reads its own exact mu column. Grids with more distinct mu (e.g. LHS with
    continuous mu) keep the per-row MU-POINTS path.
    """
    if not grid_zarr or not os.path.isdir(grid_zarr):
        return None
    import zarr

    root = zarr.open_group(grid_zarr, mode="r")
    if "mu" not in root:
        return None
    if "output_mode" in root:
        modes = {str(v).strip().lower() for v in np.asarray(root["output_mode"][:]).tolist()}
        if modes != {"intensity"}:
            return None
    mu = np.asarray(root["mu"][:], dtype=np.float64)
    mu = mu[np.isfinite(mu)]
    unique_mu = sorted({round(float(m), 9) for m in mu})
    if not unique_mu or len(unique_mu) > _MAX_BSYN_MU_POINTS:
        return None
    return unique_mu


def _resolve_linelists(
    ts_cfg: Dict[str, Any],
    pipeline_cfg: Mapping[str, Any],
    cache_fallback: str,
    report_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Decide the line lists for this run, print why, and save the decision; edits ts_cfg in place.

    ``paths.linelist_files: "auto"`` is replaced by the concrete files, so the
    materialized config records exactly what bsyn reads. Explicit lists are kept
    as written. Either way the pipeline prints a table of every line list in
    ``linelist_path`` (used or not, and why) with warnings for uncovered
    wavelengths and missing hydrogen, and writes it to
    ``report_dir/linelists_used.{txt,json}``. Returns the report (None when the
    window or folder is unknown and nothing can be checked).
    """
    paths = ts_cfg.get("paths")
    if not isinstance(paths, dict):
        return None
    molecules = paths.pop("molecules", False)
    margin = paths.pop("linelist_margin", None)
    hydrogen = paths.pop("hydrogen", True)
    try:
        import linelists as ll
    except ImportError:
        sys.path.insert(0, SCRIPT_DIR)
        import linelists as ll

    synth = (pipeline_cfg.get("grid") or {}).get("synthesis") or {}
    params = ts_cfg.get("synthesis_parameters") or {}
    lo = synth.get("lam_min", params.get("lambda_min"))
    hi = synth.get("lam_max", params.get("lambda_max"))
    project_root = str(ts_cfg.get("project_root") or REPO_ROOT)
    base = str(paths.get("linelist_path") or "input_files/linelists")
    if not os.path.isabs(base):
        base = os.path.join(project_root, base)
    base = os.path.abspath(base)
    files = paths.get("linelist_files")
    auto = ll.is_auto(files)

    if not auto:
        if molecules:
            raise ValueError('paths.molecules only applies with linelist_files: "auto"; list molecular files explicitly otherwise')
        if hydrogen is not True and hydrogen is not None:
            raise ValueError('paths.hydrogen only applies with linelist_files: "auto"; list DATA/Hlinedata explicitly otherwise')
    if lo is None or hi is None:
        if auto:
            raise ValueError('linelist_files: "auto" needs grid.synthesis.lam_min and lam_max')
        return None

    # auto: the hydrogen list to add, or False when the user turned it off (no warning then).
    # explicit: None, i.e. never add hydrogen but warn when no listed file has it.
    h_list: Any = None
    if auto:
        h_list = (hydrogen if isinstance(hydrogen, str) else os.path.join(project_root, "DATA", "Hlinedata")) \
            if hydrogen else False
    kwargs = {} if margin is None else {"margin": float(margin)}
    cache = ll.cache_dir_for(base, cache_fallback)
    if auto:
        resolved, report = ll.plan_linelists(base, float(lo), float(hi), cache_dir=cache, molecules=molecules,
                                             hydrogen=h_list, **kwargs)
        paths["linelist_path"] = base
        paths["linelist_files"] = resolved
    else:
        if not files:
            return None
        try:
            from run_turbospectrum import resolve_linelist_paths
            explicit = resolve_linelist_paths(base, list(files) if not isinstance(files, str) else [files])
        except (OSError, ValueError):
            return None  # missing files are reported by the synthesis preflight
        _, report = ll.plan_linelists(base, float(lo), float(hi), cache_dir=cache, explicit=explicit, **kwargs)

    text = ll.format_report(report)
    sys.stdout.flush()
    for line in text:  # flushed line by line so warnings (stderr) stay next to the table in a combined log
        print(f"[pipeline] {line}", file=sys.stderr if "WARNING" in line else sys.stdout, flush=True)
    if report_dir:
        try:
            os.makedirs(report_dir, exist_ok=True)
            for name, payload in (("linelists_used.txt", "\n".join(text) + "\n"),
                                  ("linelists_used.json", json.dumps(report, indent=1, default=str) + "\n")):
                target = os.path.join(report_dir, name)
                tmp = f"{target}.tmp-{os.getpid()}"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp, target)
            print(f"[pipeline]   (saved to {os.path.join(report_dir, 'linelists_used.txt')} and .json)")
        except OSError as exc:
            print(f"[pipeline] could not save the line-list report: {exc}", file=sys.stderr)
    return report


def _write_temp_turbospectrum_config(
    pipeline_cfg: Mapping[str, Any],
    config_dir: str,
    scratch: Optional[str],
    grid_zarr: Optional[str] = None,
    run_root: Optional[str] = None,
) -> str:
    """Write a Turbospectrum config JSON file derived from pipeline_cfg."""
    ts_cfg = dict(pipeline_cfg.get("turbospectrum") or {})
    ts_cfg = _strip_private_keys(ts_cfg)

    base_cfg_path_raw = ts_cfg.get("config")
    overrides = ts_cfg.pop("overrides", None)
    if base_cfg_path_raw:
        base_cfg_path = _abs_from(config_dir, str(base_cfg_path_raw))
        ts_cfg = _strip_private_keys(_load_json(base_cfg_path))
    # Overrides apply on top of either a base config file or the inline block
    # (they used to be dropped silently for inline configs).
    if overrides:
        if not isinstance(overrides, Mapping):
            raise ValueError("turbospectrum.overrides must be a JSON object")
        ts_cfg = _deep_merge(ts_cfg, _normalize_synthesis_overrides(overrides, config_dir))

    # Ensure project_root is set to something usable on the current machine.
    project_root = ts_cfg.get("project_root")
    if not project_root or not os.path.isdir(str(project_root)):
        ts_cfg["project_root"] = REPO_ROOT

    # Single NLTE switch: when the grid asks for NLTE, enable it in the synthesis
    # config so NLTE intent is expressed once (grid.synthesis.calculation_mode).
    calc_mode = ((pipeline_cfg.get("grid") or {}).get("synthesis") or {}).get("calculation_mode")
    try:
        from nlte_config import apply_single_nlte_switch
    except ImportError:
        sys.path.insert(0, SCRIPT_DIR)
        from nlte_config import apply_single_nlte_switch
    apply_single_nlte_switch(
        ts_cfg,
        calc_mode,
        warn=lambda msg: print(f"[pipeline] WARNING: {msg}", file=sys.stderr),
    )

    # Single output_mode switch: grid.synthesis.output_mode is authoritative,
    # so users don't repeat it under turbospectrum.synthesis_parameters.
    grid_output_mode = ((pipeline_cfg.get("grid") or {}).get("synthesis") or {}).get("output_mode")
    if grid_output_mode is not None:
        synth_params = ts_cfg.setdefault("synthesis_parameters", {})
        if not isinstance(synth_params, dict):
            raise ValueError("turbospectrum.synthesis_parameters must be a JSON object")
        existing = synth_params.get("output_mode")
        if existing is not None and str(existing).strip().lower() != str(grid_output_mode).strip().lower():
            print(
                f"[pipeline] WARNING: grid.synthesis.output_mode={grid_output_mode!r} disagrees with "
                f"turbospectrum.synthesis_parameters.output_mode={existing!r}; using the grid value. "
                "Set output_mode only under grid.synthesis to avoid the duplicate.",
                file=sys.stderr,
            )
        synth_params["output_mode"] = str(grid_output_mode)

    synth_params = ts_cfg.get("synthesis_parameters")
    mu_sampling = synth_params.get("mu_sampling") if isinstance(synth_params, dict) else None
    has_points = isinstance(mu_sampling, dict) and bool(mu_sampling.get("points"))
    if not has_points and not ts_cfg.get("mu_points_file"):
        points = _shared_mu_points(grid_zarr)
        if points:
            synth_params = ts_cfg.setdefault("synthesis_parameters", {})
            ms = synth_params.setdefault("mu_sampling", {})
            ms["points"] = points
            ms["min"], ms["max"] = points[0], points[-1]
            ms.setdefault("count", 1)
            if str(ms.get("mode", "")).strip().lower() in {"", "none"}:
                ms["mode"] = "nearest"  # each row reads its own mu column
            print(f"[pipeline] Shared mu axis ({len(points)} points): one bsyn call per physical point.")

    _resolve_linelists(
        ts_cfg, pipeline_cfg,
        cache_fallback=os.path.join(run_root or os.path.join(config_dir, ".pipeline_tmp"), "tmp", "linelists"),
        report_dir=run_root or None,
    )

    # Place the temp config next to scratch if provided (good for HPC), else in config dir.
    base = scratch or os.path.join(config_dir, ".pipeline_tmp")
    os.makedirs(base, exist_ok=True)
    tmp_path = os.path.join(base, f"turbospectrum_config.{int(time.time())}.{os.getpid()}.json")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(ts_cfg, handle, indent=2, sort_keys=True)
    return tmp_path


def _nlte_preflight_or_exit(pipeline_cfg: Mapping[str, Any], config_dir: str) -> None:
    """Fail fast (before synthesis) if NLTE is on but its inputs are missing."""
    try:
        from nlte_config import preflight_nlte_from_config
    except ImportError:
        sys.path.insert(0, SCRIPT_DIR)
        from nlte_config import preflight_nlte_from_config

    project_root = _get_project_root(pipeline_cfg)
    result = preflight_nlte_from_config(
        pipeline_cfg, config_dir=config_dir, project_root=project_root
    )
    if not result["enabled"] or not result["problems"]:
        return
    print("\nNLTE preflight failed — synthesis would not produce NLTE spectra:", file=sys.stderr)
    for line in result["problems"]:
        print(f"  {line}" if line else "", file=sys.stderr)
    print(
        "\nFix the above (or re-run with --skip-nlte-preflight to bypass this check).",
        file=sys.stderr,
    )
    raise SystemExit(2)


def _get_project_root(pipeline_cfg: Mapping[str, Any]) -> str:
    ts_cfg = pipeline_cfg.get("turbospectrum") if isinstance(pipeline_cfg.get("turbospectrum"), Mapping) else {}
    for candidate in (ts_cfg.get("project_root"), (ts_cfg.get("overrides") or {}).get("project_root")):
        if candidate and os.path.isdir(str(candidate)):
            return str(candidate)
    return REPO_ROOT


def _find_flag_value(cmd: list[str], flag: str) -> tuple[Optional[int], Optional[str]]:
    for idx, token in enumerate(cmd[:-1]):
        if token == flag:
            return idx + 1, cmd[idx + 1]
    return None, None


def _replace_flag_value(cmd: list[str], flag: str, value: str) -> list[str]:
    updated = list(cmd)
    idx, _ = _find_flag_value(updated, flag)
    if idx is None:
        updated.extend([flag, value])
    else:
        updated[idx] = value
    return updated


def _synthesis_passthrough_args(runtime: dict, allow_incomplete_provenance: bool, *, sharded: bool) -> list[str]:
    """runtime.* failure/batching knobs -> synthesis CLI flags."""
    keys = [("max_failures", "--max-failures"), ("fail_fast_after", "--fail-fast-after")]
    if sharded:  # only the shard runner batches adaptively
        keys.append(("batch_size", "--batch-size"))
    out: list[str] = []
    for key, flag in keys:
        if runtime.get(key) is not None:
            out += [flag, str(int(runtime[key]))]
    if allow_incomplete_provenance:
        out.append("--allow-incomplete-provenance")
    return out


def _is_sigkill_returncode(returncode: int) -> bool:
    return int(returncode) in (-9, 137)


def _run(cmd: list[str]) -> None:
    current_cmd = list(cmd)

    while True:
        try:
            subprocess.run(current_cmd, check=True)
            return
        except subprocess.CalledProcessError as exc:
            _, workers_raw = _find_flag_value(current_cmd, "--workers")
            try:
                workers = int(str(workers_raw)) if workers_raw is not None else None
            except ValueError:
                workers = None

            if _is_sigkill_returncode(exc.returncode) and workers and workers > 1:
                next_workers = max(1, workers // 2)
                if next_workers == workers:
                    raise
                print(
                    "Synthesis subprocess was killed with SIGKILL while using "
                    f"{workers} workers; retrying with {next_workers}.",
                    file=sys.stderr,
                )
                current_cmd = _replace_flag_value(current_cmd, "--workers", str(next_workers))
                continue

            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="Path to pipeline JSON config (see configs/pipeline/config_pipeline.example.json)",
    )
    parser.add_argument("--skip-grid", action="store_true", help="Skip grid generation step")
    parser.add_argument("--skip-synthesis", action="store_true", help="Skip synthesis step")
    parser.add_argument(
        "--skip-nlte-preflight",
        action="store_true",
        help="Skip the pre-synthesis NLTE input check (run scripts/validate_nlte_config.py manually).",
    )

    parser.add_argument(
        "--synthesis-mode",
        default="full",
        choices=["full", "sharded"],
        help="Run synthesis as one job (full) or as a shard (sharded).",
    )
    parser.add_argument("--shard-index", type=int, default=None, help="Shard index for sharded mode (0-based)")
    parser.add_argument("--shard-count", type=int, default=None, help="Total number of shards for sharded mode")

    parser.add_argument("--workers", type=int, default=None, help="Override worker process count")
    parser.add_argument("--scratch", default=None, help="Optional scratch dir (passed through to synthesis)")
    parser.add_argument("--no-scratch", action="store_true", help="Disable automatic scratch override (e.g. to use paths from config)")
    parser.add_argument(
        "--output",
        default=None,
        dest="output_tmp",
        metavar="TMP_PATH",
        help="Temp path for atomic write: write to TMP_PATH, then rename to final. Use for stability (avoids partial shards).",
    )
    parser.add_argument(
        "--allow-incomplete-provenance",
        action="store_true",
        help="Forwarded to synthesis (also enabled by runtime.allow_incomplete_provenance).",
    )
    args = parser.parse_args()

    cfg_path = os.path.abspath(args.config)
    cfg_dir = os.path.dirname(cfg_path)
    # Keys starting with "_" are documentation at every level (see README); strip them once here so
    # e.g. grid.abundances._note never becomes a grid column.
    pipeline_cfg = _strip_private_keys(_load_json(cfg_path))

    runtime = dict(pipeline_cfg.get("runtime") or {})
    outputs = _resolve_outputs(pipeline_cfg)

    scratch = args.scratch or runtime.get("scratch")
    workers = args.workers or runtime.get("workers")
    chunk_rows = int(runtime.get("chunk_rows", 128))
    allow_incomplete = bool(args.allow_incomplete_provenance or runtime.get("allow_incomplete_provenance"))

    run_root = _abs_from(cfg_dir, outputs.get("run_root")) or ""
    grid_zarr = _abs_output_from(run_root, cfg_dir, outputs.get("grid_zarr"))
    if not grid_zarr:
        raise ValueError("outputs.grid_zarr is required")

    if not args.skip_grid:
        _generate_grid(pipeline_cfg, config_dir=cfg_dir)
    else:
        print("Skipping grid generation.")

    if args.skip_synthesis:
        print("Synthesis deferred for this invocation (--skip-synthesis).")
        return

    if not args.skip_nlte_preflight:
        _nlte_preflight_or_exit(pipeline_cfg, config_dir=cfg_dir)

    ts_cfg_path = _write_temp_turbospectrum_config(pipeline_cfg, config_dir=cfg_dir, scratch=scratch, grid_zarr=grid_zarr,
                                                 run_root=run_root)

    def _shard_cmd(shard_index: int, shard_count: int, out_zarr: str) -> list[str]:
        # run_turbospectrum_shard.py uses strided sharding (index::count).
        cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "run_turbospectrum_shard.py"),
            "--grid-zarr", grid_zarr,
            "--config", ts_cfg_path,
            "--output-zarr", out_zarr,
            "--shard-index", str(shard_index),
            "--shard-count", str(shard_count),
        ]
        if workers:
            cmd += ["--workers", str(workers)]
        if scratch:
            cmd += ["--scratch", str(scratch)]
        if args.no_scratch:
            cmd.append("--no-scratch")
        if args.output_tmp:
            cmd += ["--output-tmp", os.path.abspath(args.output_tmp)]
        return cmd + _synthesis_passthrough_args(runtime, allow_incomplete, sharded=True)

    if args.synthesis_mode == "full":
        # One engine for every mode: "full" is the whole grid as a single
        # shard, merged exactly as a PBS run would be, so both produce the
        # same schema and provenance.
        out_zarr = _abs_output_from(run_root, cfg_dir, outputs.get("spectra_zarr"))
        if not out_zarr:
            raise ValueError("outputs.spectra_zarr is required for synthesis-mode=full")
        _ensure_parent(out_zarr)
        shard_zarr = f"{out_zarr}.shard_0_of_1.zarr"
        try:
            _run(_shard_cmd(0, 1, shard_zarr))
        except subprocess.CalledProcessError as exc:
            # The shard runner saves the shard, then exits non-zero when rows
            # failed. Failed rows are dropped by the merge, so carry on if the
            # shard exists; anything else (no shard written) is fatal.
            if not os.path.isdir(shard_zarr):
                raise
            print(
                f"[pipeline] WARNING: synthesis exited {exc.returncode} with failed rows; "
                "merging and dropping them (see dropped_* attrs).",
                file=sys.stderr,
            )
        merge_cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "merge_spectra_shards.py"),
            "--shard", shard_zarr,
            "--grid-zarr", grid_zarr,
            "--output-zarr", out_zarr,
            "--chunk-rows", str(chunk_rows),
        ]
        if allow_incomplete:
            merge_cmd.append("--allow-incomplete-provenance")
        subprocess.run(merge_cmd, check=True)
        shutil.rmtree(shard_zarr, ignore_errors=True)
        print(f"Wrote synthesized spectra Zarr: {out_zarr}")
        return

    # Sharded synthesis: user runs this script multiple times with different shard-index
    # (e.g. separate PBS jobs), writing separate outputs per shard.
    shard_index = args.shard_index
    shard_count = args.shard_count
    if shard_index is None or shard_count is None:
        raise ValueError("--shard-index and --shard-count are required for synthesis-mode=sharded")

    template = outputs.get("spectra_shard_template")
    if not template:
        raise ValueError("outputs.spectra_shard_template is required for synthesis-mode=sharded")
    out_zarr = _abs_output_from(run_root, cfg_dir, str(template).format(shard_index=shard_index))
    _ensure_parent(out_zarr)
    _run(_shard_cmd(shard_index, shard_count, out_zarr))
    print(f"Wrote shard spectra Zarr: {out_zarr}")


if __name__ == "__main__":
    main()
