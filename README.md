# Turbospectrum NLTE + ML grid pipeline

[![tests](https://github.com/maja-jablonska/Turbospectrum_NLTE/actions/workflows/tests.yml/badge.svg)](https://github.com/maja-jablonska/Turbospectrum_NLTE/actions/workflows/tests.yml)

A config-driven, restartable Python pipeline around the **Turbospectrum** LTE/NLTE
radiative-transfer code, for generating **large synthetic stellar spectral grids**
(10^4 to 10^6 spectra) for machine-learning emulators and training sets.

> [!IMPORTANT]
> **This is a utility wrapper. All the physics is Turbospectrum.** Every spectrum this pipeline produces is
> computed by Turbospectrum (Bertrand Plez et al.); the wrapper only prepares inputs, runs the code many times and
> collects the results. **If you use it, cite the original Turbospectrum papers**: Alvarez & Plez (1998),
> Plez (2012) and, for NLTE and this version of the code, Gerber et al. (2023), plus the line lists, model
> atmospheres and NLTE model atoms your configuration uses. Full list in [Citing](#citing).

What the wrapper adds on top of Turbospectrum:

- **One config file per grid.** Latin-hypercube (ML) or regular Cartesian sampling, wavelength window,
  LTE/NLTE switch, line lists, atmospheres and outputs all come from one JSON file, and that config's
  hash goes into the output provenance.
- **Shard-first, resumable synthesis.** The grid is split into independent shards that can run on a laptop,
  a workstation pool or an HPC array job. Interrupted runs resume only the missing shards, and every write is
  atomic (temp file + rename).
- **ML-ready output.** Spectra go into a chunked Zarr store with parameters, wavelengths, provenance
  (config hash, git SHA, line list / atmosphere identifiers) and an `index.parquet` lookup table.
  Rechunking/splitting tools and a JAX dataloader are included.
- **Validation before merge.** Shard completeness, wavelength consistency and NaN checks fail loudly.
- **MARCS atmosphere handling.** Nearest-model selection or on-the-fly interpolation, with grid-bounds warnings.

The Fortran code in `source/` is **Turbospectrum (v20, with NLTE)** by Bertrand Plez (LUPM, Montpellier),
in collaboration with Jeff Gerber, Ekaterina Magg and Maria Bergemann; the upstream repository is
[bertrandplez/Turbospectrum_NLTE](https://github.com/bertrandplez/Turbospectrum_NLTE) and its documentation is in
`DOC/`. The Python wrapper (`scripts/`, `configs/`, `tests/`, `notebooks/`) is by Maja Jablonska.

> **Status:** used in production for HARPS-range FGK(M) grids on NCI Gadi (PBS). Local runs work on
> Linux/macOS. PBS templates for Gadi live in `examples/gadi/`; other schedulers (e.g. Slurm) can
> drive the same per-shard command, see [HPC on other clusters](#hpc-on-other-clusters).

## Quickstart (local, about 10 minutes)

```bash
git clone https://github.com/maja-jablonska/Turbospectrum_NLTE.git && cd Turbospectrum_NLTE
python -m pip install -r requirements-dev.txt     # Python >= 3.11
make -C exec-gf all                               # needs gfortran; builds babsma_lu, bsyn_lu
make -C interpolator                              # MARCS interpolator (for atmosphere interpolation)
./scripts/download_data.sh --atmospheres MARCS --linelists
python scripts/pipeline_from_config.py --config configs/pipeline/config_quickstart.example.json
```

That synthesizes 8 spectra over 8500-8570 A into `runs/quickstart/outputs/zarr/synthesized_spectra.zarr`.
For a real grid, copy `config_pipeline.example.json` and follow the [Setup Guide](#setup-guide).

**Tutorials:** [`notebooks/tutorials/`](notebooks/tutorials/) has executed notebooks. *Your first grid* covers sampling, output, line-list coverage and why to interpolate atmospheres. *From grid to emulator* covers checks, ML layout, JAX dataloaders and training a small MLP. *NLTE spectra* covers fetching departure coefficients and LTE vs NLTE on the same grid.

```python
import zarr
z = zarr.open("runs/quickstart/outputs/zarr/synthesized_spectra.zarr", mode="r")
z["flux"].shape, z["wavelength"][:5], list(z["param_names"][:])
```

## Citing

**Cite Turbospectrum, not (only) this wrapper.** The spectra are Turbospectrum's; this repository is a utility
that runs it at scale. Following the Credits section of the Turbospectrum documentation
(`DOC/Turbospectrum_v20_Documentation_v6.pdf`), please cite:

**The code**
- Alvarez, R. & Plez, B. 1998, A&A, 330, 1109
- Plez, B. 2012, *Turbospectrum: Code for spectral synthesis*, Astrophysics Source Code Library, ascl:1205.004
- Gerber, J. M., Magg, E., Plez, B., et al. 2023, A&A, 669, A43: NLTE in Turbospectrum (v20), the version included here

**The data your configuration uses**
- Line lists: the Gaia-ESO line list, Heiter, U., Lind, K., Bergemann, M., et al. 2021, A&A, 645, A106, with the
  updates described in Magg, E., Bergemann, M., Serenelli, A., et al. 2022, A&A, 661, A140; VALD (Ryabchikova, T.,
  Piskunov, N., Kurucz, R. L., et al. 2015, Phys. Scr., 90, 054005); and the original sources of the atomic and
  molecular data (Turbospectrum documentation, Sec. 6.2)
- Model atmospheres: MARCS, Gustafsson, B., Edvardsson, B., Eriksson, K., et al. 2008, A&A, 486, 951
- NLTE: the model atom and departure-coefficient papers for each element you treat in NLTE (H, O, Na, Mg, Si, Ca,
  Ti, Mn, Fe, Co, Ni, Sr, Ba, ...), listed in the documentation's Credits section and collected, ready for LaTeX,
  in `DOC/public-ref-NLTE-TS.bib`

**This wrapper** (optional, as software you used): see `CITATION.cff`. GitHub's "Cite this repository" button
deliberately shows Gerber et al. (2023) as the preferred citation; the file also holds the wrapper's own
metadata and the other papers above.

## Related wrappers

- TSFitPy (spectral fitting): https://github.com/JGerbs13/TSFitPy
- TurboSpectrum-Wrapper: https://github.com/EkaterinaSe/TurboSpectrum-Wrapper/
- TASS (grid generation by Ida Hellqvist): https://github.com/littlepadawan/TASS,
  thesis: https://uu.diva-portal.org/smash/record.jsf?pid=diva2:1880829

Molecular line lists: https://box.in2p3.fr/s/Sn72KPCmC8rYQqa. NLTE documentation is in `DOC/`.

## Setup Guide

End-to-end, from a fresh clone to a synthesized spectra store. Each step links to a deeper section below.

### 0. Prerequisites

- A Fortran compiler: `gfortran` (default), or Intel `ifort` / `ifx`.
- Python 3.11+ with the pipeline dependencies:
  ```bash
  python -m pip install -r requirements-dev.txt
  # optional extras: requirements-flax-ml.txt (JAX training stack), astropy/pyvo (survey downloaders)
  ```

### 1. Build the Fortran binaries

```bash
cd exec-gf && make all        # builds babsma_lu and bsyn_lu in exec-gf/
# Intel alternatives: exec-intel (ifort) or exec-ifx (ifx)
```

The model-atmosphere interpolator builds with `make -C interpolator` (needed for `model_atmosphere.selection: "interpolate"`). See `interpolator/readme` for the other interpolators.

### 2. Download input data

Model atmospheres, line lists, and (optionally) NLTE data:

```bash
./scripts/download_data.sh --all         # atmospheres + line lists; or pick parts: --atmospheres MARCS / --linelists
```

See [Downloading Data](#downloading-data) for all options. Files land under `input_files/` and `DATA/`.

### 3. Configure (one file)

Copy the canonical template and edit the four sections:

```bash
cp configs/pipeline/config_pipeline.example.json configs/pipeline/config_pipeline.json
```

| Section | What to set |
|---|---|
| `grid` | `sampling` mode (see below), the wavelength window (`synthesis.lam_min/lam_max/lam_step`), `output_mode` (`Flux`/`Intensity`), and the `io` compression block. |
| `turbospectrum` | `paths.model_atmosphere_path`, the line lists (`paths.linelist_files: "auto"`, see [Line lists](#line-lists)), compiler (`gf`/`intel`). For NLTE just set `grid.synthesis.calculation_mode: "NLTE"` (the single switch — see [NLTE Quickstart](#nlte-quickstart)); `nlte.enabled` + the info file are derived. |
| `outputs` | Just `run_root` — all grid/spectra paths default to `outputs/...` under it. |
| `runtime` | `workers` (null = auto), `chunk_rows`, optional `scratch`. |

Conventions that keep configs consistent:
- **Sampling mode**: set `grid.sampling` to choose how the parameter grid is built — `"lhs"` (Latin-Hypercube: `num_samples` + `bounds`) or `"grid"` (regular Cartesian product: `grid.axes`, e.g. `"teff": "3800:7500:250"`). The **same** `pipeline_from_config.py` command runs either mode and produces the same column schema. Omit `sampling` and it auto-detects (an `axes` block → `grid`, otherwise `lhs`), so existing configs keep working unchanged.
- **Paths**: set `run_root` once; leave output paths to their defaults (`_DEFAULT_OUTPUT_PATHS` in `scripts/pipeline_from_config.py`). Override a single key only when you need to deviate.
- **Compression**: use the grouped `grid.io` block (`csv_compression`, `csv_compression_level`, `zarr_chunks`, `zarr_compressor`). It is read identically by every grid path; omit it to accept the `zstd` defaults.
- **Comments**: any key starting with `_` is documentation and is stripped before use.

#### Line lists

```json
"paths": { "linelist_path": "input_files/linelists", "linelist_files": "auto", "molecules": true }
```

| key | default | meaning |
|---|---|---|
| `linelist_files` | (none) | `"auto"`, or an explicit list of files / globs / directories relative to `linelist_path` |
| `molecules` | `false` | with `"auto"`: `true` adds every molecular list covering the window, or give name fragments, e.g. `["CH", "CN", "TiO"]` |
| `hydrogen` | `true` | with `"auto"`: add `DATA/Hlinedata` (or the path given here), the only source of H I lines |
| `linelist_margin` | `25` | with `"auto"`: Å added on both sides of the window when selecting and trimming |

**What happens, step by step.** With `"auto"` the pipeline:
1. scans `linelist_path` once and caches the result in `linelist_path/.cache/`, or under `run_root/tmp/linelists` if
   that folder is read-only. Folders named `obsolete*` or `convert*` are not scanned;
2. takes every atomic list with lines between `grid.synthesis.lam_min - margin` and `lam_max + margin`. The margin
   matters: a strong line just outside the window still puts its wing inside. It stops with an error if two atomic
   lists cover the same wavelengths (for example an old and a new release side by side), because bsyn would count
   those lines twice;
3. adds `DATA/Hlinedata`. None of the downloadable atomic lists contains hydrogen, and bsyn computes H I lines
   (Balmer, Paschen, ... with Stark broadening) only from a line list that has them, so without it they are missing;
4. with `molecules`, writes a copy of each molecular list cut to the same window into the cache and hands bsyn the
   copy. They ship zipped, which bsyn cannot read; they are 2.6 GB unpacked, and bsyn reads every line of every list
   for each star;
5. replaces `"auto"` in the run's materialized config by the absolute paths of those files, so the run's config hash
   and provenance (`linelist_manifest.json` in each shard, with a SHA-256 per file) refer to the actual files.

With an explicit list nothing is added or removed: bsyn reads exactly the files you list.

**What the pipeline tells you.** Every synthesis run (with `"auto"` or an explicit list) prints a table of *every*
line list in `linelist_path`, whether bsyn reads it, and why, and saves it as `run_root/linelists_used.txt` and
`run_root/linelists_used.json`. For the quickstart window:

```text
Line lists for 8500-8570 A, from linelist_files = "auto"
  folder: .../input_files/linelists
  files are chosen on 8475-8595 A (the window +/- 25 A margin for line wings)
  used  kind       lines in 8500-8570  file                                              covers [A]            why
  YES   atomic                  1,126  nlte_only_ges_linelist_4sep2026.txt               4750-6850, 8500-8950  atomic lines in the window
  YES   atomic                      0  vald_8000_8500_and_8950_9800_nlte_4sep_2026.txt   8000-8500, 8950-9800  none in the window, 1,593 in the margin (wings of lines just outside)
  YES   hydrogen                    2  DATA/Hlinedata                                    921-75004             H I lines (Balmer, Paschen, ...); no atomic list has them
  no    atomic                      0  vald_3700_4750_nlte_4sep2026.txt                  3700-4750             no lines in the window
  no    atomic                      0  vald_6850_8000_nlte_4sep2026.txt                  6850-8000             no lines in the window
  no    molecular             282,264  27 lists in molecules-420-920nm                                         molecules are off ("molecules": true adds them); 21 of them have lines in the window
  folders not scanned: convert_lte_to_nlte, obsolete_linelists
  -> bsyn reads 3 files (1,128 lines in the window)
```

Read it as: `YES` rows are what bsyn reads; `no` rows say why a file is left out. Lines are counted inside the
window itself, so a list used only for the margin shows 0 there and says so. With an explicit list the same table
marks files you did not list that have lines in the window, and `WARNING` lines follow the table when part of the
window has no atomic lines (naming the file that covers it) or when no listed file has hydrogen. The `.json` file
holds the same information per file (`used`, `reason`, `lines_in_window`, `bsyn_reads`: the path bsyn opens, which
for molecules is the trimmed copy).

Before a run, see what a directory holds and what a window would get:

```bash
python3 scripts/linelists.py                                  # coverage of every list
python3 scripts/linelists.py --range 8480 8580                # the table above for any window
python3 scripts/linelists.py --range 8480 8580 --molecules    # ... with molecules, one row per list
```

`"auto"` is expanded by `pipeline_from_config.py` and by `spectrum_api.synthesize_spectrum`, where it is also the
default. Calling `run_turbospectrum.py` directly needs explicit files.

For specialized starting points: regular Cartesian grids → `config_regular_grid.example.json`; minimal NLTE (single switch) → `config_nlte_minimal.example.json`; NLTE Fe with per-abundance ASCII departures → `config_regular_grid_nlte_fe.example.json`; intensity (mu) runs → `config_regular_grid_nlte_fe_intensity.example.json`. The full annotated schema lives in `configs/synthesis/config_sample_comprehensive.json`.

### 4. Run

```bash
python3 scripts/pipeline_from_config.py --config configs/pipeline/config_pipeline.json
```

This generates the grid (CSV + Zarr + `index.parquet`) and synthesizes spectra into one Zarr store. See [Run The Pipeline](#2-run-the-pipeline-single-command) for phase splits, resets, and sharded HPC runs.

### 5. Inspect outputs

Under `run_root`:
- `outputs/grids/parameter_grid.zarr` + `index.parquet` — the parameter grid and lookup table.
- `outputs/zarr/synthesized_spectra.zarr` — the spectra (`params`, `flux`, wavelength).

Load one spectrum by parameters with `scripts/lazy_spectrum_loader.py`, or stream batches for training with `scripts/jax_spectra_dataloader.py` (both shown under [Workflow](#workflow)).

### Next steps

- **HPC (Gadi/PBS)**: [Main Gadi Synthesis](#main-gadi-synthesis-pbs) and [Regular-grid Gadi Synthesis](#regular-grid-gadi-synthesis-pbs).
- **Large/sharded runs**: [Optional Sharded Runs + Merge](#3-optional-sharded-runs--merge) and [Shard Layout And Chunking](#shard-layout-and-chunking).
- **Tests**: `python3 -m pytest tests/ -v` (see [Testing](#testing)).

## NLTE Quickstart

NLTE is a **single switch**: set `grid.synthesis.calculation_mode: "NLTE"` and the pipeline turns on `nlte.enabled` and defaults the species map (`DATA/SPECIES_LTE_NLTE.dat`) for you — you no longer keep two flags in sync.

**Recommended path (verified end to end in [Tutorial 3](notebooks/tutorials/03_nlte_grid.ipynb)):** fetch departure
coefficients for only the MARCS models your grid uses, then point an `nlte_ascii_departures` block at them.

```bash
# 1. Departures for your parameter box: streams the element's grid once, keeps only the selected models
#    (Fe example: ~1.6 GB streamed, ~30 MB written; the full Fe grid is 4.2 GB, Ti's is 27 GB zipped)
python3 scripts/fetch_nlte_departures.py Fe --teff 4500:6500 --logg 2:5 --feh=-2:0.5 --turb 02 --dry-run
python3 scripts/fetch_nlte_departures.py Fe --teff 4500:6500 --logg 2:5 --feh=-2:0.5 --turb 02

# 2. In your pipeline config: grid.synthesis.calculation_mode = "NLTE", plus
#    "nlte_ascii_departures": {"directory": "input_files/nlte_data/ascii/Fe", "species": "Fe",
#                              "abundance_column": "feh", "abundance_scale": "relative", "match": "nearest"}
#    The Fe model atom and species map ship in DATA/. With model_atmosphere.selection = "interpolate"
#    the departures are interpolated too (see "NLTE on interpolated atmospheres" below).

# 3. Check, then run
python3 scripts/validate_nlte_config.py --config configs/pipeline/my_nlte.json
python3 scripts/pipeline_from_config.py --config configs/pipeline/my_nlte.json
```

Departures for several elements (each gets its own departure directory and species map):

```bash
python3 scripts/setup_nlte.py Fe Mg Ca --teff 4500:6500 --logg 3.5:5 --feh=-2:0.5 --turb 02
```

For elements other than Fe the script also downloads the model atom and writes
`input_files/nlte_data/species_maps/SPECIES_LTE_NLTE_<El>.dat`. It prints the `nlte_info_file` line to add, and the
grid needs a `[X/Fe]` column named after the element (e.g. `mg` in `grid.abundances`).

To treat several elements in NLTE **in the same run**, make `nlte_ascii_departures` a list with one entry per
element. Each entry takes the keys of the single form plus an optional `model_atom`:

```json
"nlte_ascii_departures": [
  {"directory": "input_files/nlte_data/ascii/Ca", "species": "Ca", "abundance_column": "ca",
   "model_atom": "input_files/nlte_data/atoms/atom.ca105b"},
  {"directory": "input_files/nlte_data/ascii/Fe", "species": "Fe", "abundance_column": "feh"}
]
```

For every star the pipeline picks one departure file per element and writes a species map with all of them set
to `'nlte'`. An element needs either a `model_atom` or a line in the `nlte_info_file` species map (Fe's is in
`DATA/SPECIES_LTE_NLTE.dat`). In the grid's rows, the selector columns hold the elements' values joined by `;`, in
list order. The per-star output columns (`nlte_ascii_species`, `nlte_ascii_departure_file_abundance`, …) are joined
the same way. A single mapping still means one element and keeps the old column layout.

By default a star takes the abundance of the departure file it was matched to (with `match: "nearest"` that can
differ from the star's own). Grids built on another solar scale are always slightly off: Fe files sit at
7.50 + [Fe/H] while `bsyn` uses 7.51. An entry's `abundance_tolerance` (dex) changes this. A file within the
tolerance counts as a match and the star keeps its own abundance; a file further away fails that star.
`bsyn` itself stops ("Change abundance in script!") unless a departure file's abundance equals the star's to
10⁻⁴ dex, so it is handed a cached copy whose abundance line is set to the star's value. The departure coefficients
are unchanged, and the source file is never modified. The output's `nlte_ascii_departure_file_abundance` and
`nlte_ascii_applied_abundance` columns record both values.

#### NLTE on interpolated atmospheres

With `turbospectrum.model_atmosphere.selection: "interpolate"` each star gets an atmosphere interpolated between
the 8 MARCS models around it, and the departure coefficients are interpolated to match. The scheme is that of
`interpolator/interpol_modeles_nlte.f`, from the Turbospectrum authors. The 8 corner models' departures are
combined depth by depth with the same trilinear (Teff, log g, [Fe/H]) weights as the atmosphere, then written on
the interpolated model's depth scale and labelled with the star's abundance. It works on the ASCII files from
`fetch_nlte_departures.py`; fetch every corner model a grid can use, not just the nodes.

There is one difference from that program. It takes each corner's departure record nearest in abundance; here a
corner's departures are interpolated linearly between the two grid abundances around the one needed. A star
sitting exactly on a node goes through the same path, with that model at weight 1. An entry's
`bracket_abundance` chooses the abundance each corner is taken at:

- `"absolute"` (default): the star's own A(X) at every corner. The grid must cover it at each corner, within
  `abundance_tolerance` of its range; otherwise that star fails with a message saying so. Use this for grids with
  several abundances per model (Ca: [Ca/Fe] -1..+1 in 0.1 dex).
- `"scaled"`: A(X) + ([Fe/H]_corner - [Fe/H]_star), the star's [X/Fe] at every corner. The corner-weighted mean is
  still the star's A(X). Use this for grids with one abundance per model, such as Fe, which has one file per
  model at 7.50 + [Fe/H]; combine it with `abundance_tolerance` for the 7.50 vs 7.51 solar scale.

Corners with zero weight (a star on a bracket face) need no departures, so a hole in the grid there does no harm.
A used corner without departures fails the star, unless the entry sets `missing_departures` (below). So does a
corner whose departure depth scale differs from its model's by more than `turbospectrum.nlte.tau_tolerance_dex`.

#### Element abundances as [X/Fe]: `turbospectrum.abundances.relative`

A grid column named after an element (`ca`, `mg`, ...) is an absolute abundance, log ε, handed to bsyn as is,
unless the element is listed in `turbospectrum.abundances.relative`:

```json
"turbospectrum": {"abundances": {"relative": ["mg", "si", "ca", "ti", "cr", "ni"]}}
```

A listed column holds [X/Fe], and bsyn gets A(X) = A(X)☉ + [Fe/H] + [X/Fe], with the Magg et al. (2022) solar
values bsyn itself uses (`ABUND_SOURCE 'magg'`). For the alpha elements (O Ne Mg Si S Ar Ca Ti) the listed
[X/Fe] is the element's total and replaces the `a` ([α/Fe]) scaling for that element; `a` still sets the
atmosphere and the unlisted alpha elements. `c`, `n` and `o` are always [X/Fe] (`o` on top of `a`) and need not
be listed. An NLTE entry for a listed element should use `"abundance_column": "<el>"` with
`"abundance_scale": "relative"`; the solar value defaults to the same table, so the departures match the
abundance bsyn uses.

#### Holes in a departure grid: `missing_departures`

Published grids have holes, models whose NLTE run did not converge (the Fe grid lacks some very metal-poor
models, for example). By default (`"error"`) a star that needs departures the grid does not have fails. With
`"missing_departures": "lte"` on an entry, that element is computed in LTE for that star instead; its other
elements stay in NLTE. This covers a model with no files at all, a requested abundance the model lacks (exact
match), a used bracket corner without files, and a used corner whose abundances stop short of the one needed
(published grids are often a step narrower at some models). Keep the sampled [X/Fe] range inside the grid's
typical coverage, so that only those edge models fall back.

Every NLTE star records which elements fell back, in the stored column `nlte_lte_fallback`: a bitmask over the
row's NLTE elements in config order (bit 0 = first entry), so 0 means fully NLTE and, for `[Ca, Fe]`, 2 means Fe
was LTE. The column is absent from LTE runs. Filter or weight on it before training.

#### Depth-scale tolerance: `turbospectrum.nlte.tau_tolerance_dex` (default **0.001 dex**, on unless you change it)

Some published departure files were computed on a slightly different version of the MARCS model they are named
after. Their log τ₅₀₀₀ differs from the model's by a few 10⁻⁴ dex at some depths. The Fe file for
`s5500_g+2.0_m1.0_t02` at [Fe/H] 0 is off by up to 3.0×10⁻⁴ dex at 42 of its 56 depths, for example. `bsyn` itself
accepts only a relative difference of 10⁻⁵ in τ (about 4×10⁻⁶ dex) and otherwise stops with "tau scales differ in
model atmos and in departure coefficient file".

The pipeline applies this rule per star:

| max \|Δ log τ₅₀₀₀\| between departure file and model | what happens |
|---|---|
| within `bsyn`'s own 10⁻⁵ check | file used as is |
| ≤ `tau_tolerance_dex` (default 0.001) | a cached copy gets the model's log τ₅₀₀₀ column; the departure coefficients are unchanged; a warning naming the file and offset is logged |
| > `tau_tolerance_dex` | the star fails with the offset in the message and is dropped and reported by the merge |

0.001 dex is a 0.23% shift in τ, far smaller than the depth spacing of a MARCS model (about 0.1–0.2 dex in log τ).
The source files are never modified. To change the tolerance, or set it to 0 to keep `bsyn`'s strict check:

```json
"turbospectrum": { "nlte": { "tau_tolerance_dex": 0 } }
```

If your config builds on a base file (`turbospectrum.config`), put the same block under `turbospectrum.overrides`.

#### Whole grids

If you need complete grids (e.g. to serve many projects), `./scripts/download_data.sh --nlte-atoms Fe Mg`
downloads only the listed elements' 1D MARCS grid, index and model atom (2-27 GB per element, kept zipped; the
sizes are printed first), and `setup_nlte.py ... --grid-dir input_files/nlte_data/departure_grids` then extracts
your box from them without streaming.

About the species map's `'binary'` entries: Turbospectrum's own NLTE switch reads *one* departure file per species,
the same for every star, which is only right for a single-atmosphere run. For grids use the per-star ASCII workflow
above (`nlte_ascii_departures`), which is what every example and tutorial in this repo does.

The pre-synthesis preflight runs in `pipeline_from_config.py`; bypass it with `--skip-nlte-preflight`.

## Downloading Data

A script is provided to download the necessary data to run Turbospectrum. This includes model atmospheres, NLTE data, and line lists. Downloads are resume-safe: existing files are skipped, and partial downloads continue where they left off. Use `--force` to re-download everything if needed.

### Usage

To use the script, run it from the command line with the desired options. You can download specific parts of the data, or all of it at once.

First, make the script executable:
```bash
chmod +x scripts/download_data.sh
```

Then, run the script with one of the following options:

*   **Download all data:**
    ```bash
    ./scripts/download_data.sh --all
    ```

*   **Download specific model atmospheres:**
    ```bash
    # Download MARCS atmospheres
    ./scripts/download_data.sh --atmospheres MARCS

    # Download STAGGER atmospheres
    ./scripts/download_data.sh --atmospheres STAGGER
    ```

*   **Download whole NLTE grids** (2-27 GB per element; for a grid of spectra `scripts/fetch_nlte_departures.py` is usually all you need):
    ```bash
    ./scripts/download_data.sh --nlte-atoms Fe Mg     # or 'all'; NLTE_INCLUDE_3D=true adds the STAGGER grids
    ```

*   **Download line lists:**
    ```bash
    ./scripts/download_data.sh --linelists
    ```

*   **Download the gold sample dataset (path configurable via `GOLD_SAMPLE_URL`/`GOLD_SAMPLE_PATH`):**
    ```bash
    ./scripts/download_data.sh --gold-sample
    ```

For more information, you can view the help message:
```bash
./scripts/download_data.sh --help
```

## Workflow

The default workflow is now a single pipeline config and a single pipeline command.  
The older split flow (manual grid/interpolation/synthesis scripts) is still available, but it is now optional legacy tooling.

### Rules-Aligned Repository Layout

The repository now separates static configuration from generated artifacts:

```text
configs/
  pipeline/      # one-config pipeline definitions
  sampling/      # grid sampling definitions
  synthesis/     # Turbospectrum runtime config
runs/
  local-dev/
    config/
    task_queue/
    logs/
      pbs/
      shards/
    outputs/
      grids/
      shards/
      zarr/
    tmp/
    reports/
```

This mirrors the operational guidance in `OPERATIONS.md` and keeps outputs immutable and easy to resume.

### 1. Edit One Pipeline Config

Start from the example and keep all run settings in one place:

```bash
cp configs/pipeline/config_pipeline.example.json configs/pipeline/config_pipeline.json
```

Then edit:
- `grid` (sampling bounds and wavelength settings)
- `turbospectrum` (paths/executables and synthesis runtime settings)
- `outputs` (grid/spectra output paths)

#### Quick sampling for machine learning

If you just need a compact, Latin-Hypercube-sampled grid for ML experiments, edit `configs/sampling/config_ml_sampling.json` to set parameter bounds, abundance defaults, and synthesis settings, then run:

```bash
python3 scripts/sample_machine_learning_grid.py  # add --resume to append up to num_samples
```

There is also a ready-made example config for a larger ML dataset:

```bash
python3 scripts/sample_machine_learning_grid.py \
  --config configs/sampling/config_ml_dataset.example.json
```

If you want one config that handles both ML grid generation and later synthesis, use the pipeline example instead:

```bash
python3 scripts/pipeline_from_config.py \
  --config configs/pipeline/config_pipeline.example.json
```

The helper writes a compressed Zarr store plus a parameter lookup parquet:
- grid Zarr: `runs/local-dev/outputs/grids/ml_parameter_grid.zarr` (override with `--zarr-output`)
- parameter index: `runs/local-dev/outputs/grids/index.parquet` (override with `--index-parquet-output` or config `index_parquet`)
- in sampling configs, `run_root` is the base directory and relative output paths like `outputs/grids/...` resolve underneath it
- after synthesis, both `turbvel` and `t_value` are preserved as numeric parameter columns in addition to `vmicro` when present in the source grid

`index.parquet` contains `row_index` and all grid parameter columns, so you can quickly filter by parameters and map directly to spectrum rows in downstream Zarr outputs. The helper uses Polars for high-throughput table construction and Zarr with configurable chunking/compression for HPC-friendly downstream ingestion. Install dependencies with `pip install polars zarr numcodecs`. You can optionally include element abundances in the Latin Hypercube by providing bounded abundance entries (`{"min": ..., "max": ...}`) in the config. Microturbulence can be sampled either continuously or discretely — see below.

#### Microturbulence (vmicro) sampling

In the **Latin-Hypercube path**, `vmicro` can be sampled two mutually exclusive ways (setting both raises an error):

- **Continuous (recommended)** — treat it like `teff`/`logg`/`feh`: add `vmicro` to `bounds` and it is drawn continuously (km/s) by the Latin Hypercube. The sampled float is stored as the synthesis microturbulence (`turbvel`, the value passed to `bsyn`), while the atmosphere label (`t_value`) is snapped to the nearest entry of `t_value_options`. This snaps the atmosphere selection to a real grid point while letting synthesis use an arbitrary value.

  ```json
  "bounds": {
    "teff":   {"min": 4000, "max": 7000},
    "logg":   {"min": 0.0,  "max": 5.0},
    "feh":    {"min": -2.5, "max": 0.5},
    "vmicro": {"min": 0.5,  "max": 3.0}
  },
  "t_value_options": ["00", "01", "02", "05"]
  ```

- **Discrete (legacy)** — set `sample_turbvel: true` with `turbvel_options` to draw from the standard `01`–`05` codes, for compatibility with the batch runners.

  ```json
  "sample_turbvel": true,
  "turbvel_options": ["01", "02", "03", "04", "05"],
  "t_value_options": ["00", "01", "02", "05"]
  ```

For a **regular (Cartesian) grid** (`sampling: "grid"`), use a numeric `vmicro` axis — a `start:end:step` range or a uniform comma list in km/s — parsed exactly like the `teff`/`logg`/`feh` axes and stored as floats. It is mutually exclusive with the legacy discrete `turbvel` axis (e.g. `"01,02,05"`), which still works.

  ```json
  "sampling": "grid",
  "axes": {
    "teff":   "4000:7000:250",
    "logg":   "0.0:5.0:0.5",
    "feh":    "-2.5:0.5:0.25",
    "vmicro": "0.5:3.0:0.5",
    "t_value_options": ["00", "01", "02", "05"]
  }
  ```

After synthesis, `turbvel`, `t_value`, and `vmicro` are all preserved as numeric parameter columns.

#### MARCS grid-bounds warnings

When the grid is generated (both LHS and regular-grid paths), the four atmosphere-selection axes are checked against the MARCS standard-composition grid envelope:

| axis     | envelope        |
|----------|-----------------|
| `teff`   | 2500–8000 K     |
| `logg`   | −1.0 to 5.5     |
| `feh`    | −5.0 to 1.0     |
| `vmicro` | 0–5 km/s        |

Sampled rows outside the envelope emit a warning naming the axis, the out-of-range row count, and the sampled range. These rows are **not** dropped — synthesis still runs by snapping to the nearest available atmosphere — but that snap clamps to the grid edge, so the stored atmosphere no longer reflects the requested parameters. Abundances are applied on top of a fixed-composition atmosphere and are deliberately not range-checked.

Override or silence the check from the config:

```json
"warn_outside_marcs_bounds": false,
"marcs_bounds": { "teff": {"min": 3000, "max": 7500} }
```

#### Limiting the nearest-atmosphere snap

Inside the envelope the MARCS grid still has holes (missing or unconverged models, e.g. no 6500 K, log g 2.0,
[Fe/H] 0.0 model at t02). In `nearest` mode such a star is silently synthesised on the closest model that does exist,
which can sit at another metallicity. Each row records the atmosphere actually used (`marcs_teff`, `marcs_logg`,
`marcs_fe_h`), and the merge prints how many rows are offset and by how much (also stored as the
`atmosphere_snap_summary` attr). To reject such rows instead, cap the offset per axis:

```json
"turbospectrum": { "model_atmosphere": { "max_snap": { "teff": 125, "logg": 0.25, "feh": 0.125 } } }
```

Rows beyond the cap fail with the offending axis in the message and are dropped and reported by the merge
(`dropped_global_index`). `{"teff": 0, "logg": 0, "feh": 0}` demands an exact MARCS node, which is what an NLTE grid
on MARCS nodes wants. `max_snap` does not apply to `selection: "interpolate"`, where the atmosphere sits at the request.

`marcs_bounds` overrides only the axes you list (e.g. to match a sub-grid you actually have on disk); unlisted axes keep their defaults.

#### JAX dataloader for spectra training

For ML training in JAX, use the built-in dataloader helper on a synthesized spectra store:

```bash
python3 scripts/jax_spectra_dataloader.py runs/local-dev/outputs/zarr/synthesized_spectra.zarr \
  --batch-size 64 \
  --input-key params \
  --target-key flux \
  --normalize-inputs
```

Programmatic usage:

```python
from scripts.jax_spectra_dataloader import create_jax_spectra_dataloaders

loaders = create_jax_spectra_dataloaders(
    zarr_path="runs/local-dev/outputs/zarr/synthesized_spectra.zarr",
    batch_size=64,
    input_key="params",
    target_key="flux",
    normalize_inputs=True,
)

for batch in loaders["train"]:
    x = batch["inputs"]   # jax.Array
    y = batch["targets"]  # jax.Array
```

Install dependencies with `pip install zarr numpy "jax[cpu]"` (or your accelerator-specific JAX build).

#### Lazy spectrum lookup by parameter combination

To fetch one spectrum lazily (without loading the full `flux` array), use:

```bash
python3 scripts/lazy_spectrum_loader.py spectra_tiny.zarr \
  --param teff=5000 \
  --param logg=4.0 \
  --param feh=-1.0 \
  --param vmicro=2.0 \
  --param a=0.0 \
  --param c=0.0 \
  --param n=0.0 \
  --param o=0.0 \
  --param r=0.0 \
  --param s=0.0
```

Programmatic usage:

```python
from scripts.lazy_spectrum_loader import LazySpectrumLoader

loader = LazySpectrumLoader("spectra_tiny.zarr")
match = loader.fetch_spectrum(
    {"teff": 5000.0, "logg": 4.0, "feh": -1.0, "vmicro": 2.0, "a": 0.0, "c": 0.0, "n": 0.0, "o": 0.0, "r": 0.0, "s": 0.0}
)
print(match.row_index, match.spectrum.shape)
```

### 2. Run The Pipeline (Single Command)

Run from one config:

```bash
python3 scripts/pipeline_from_config.py --config configs/pipeline/config_pipeline.json
```

This command will:
- generate the grid outputs (CSV + Zarr + `index.parquet`)
- synthesize spectra into a single output Zarr using multiprocessing

You can still split phases only when needed:

```bash
python3 scripts/pipeline_from_config.py --config configs/pipeline/config_pipeline.json --skip-synthesis
python3 scripts/pipeline_from_config.py --config configs/pipeline/config_pipeline.json --skip-grid
```

If you need to reset generated outputs/state before a fresh run:

```bash
# dry-run (shows what would be removed)
python3 scripts/clean_pipeline_outputs.py --config configs/pipeline/config_pipeline.json

# apply deletion
python3 scripts/clean_pipeline_outputs.py --config configs/pipeline/config_pipeline.json --apply
```

### 3. Optional Sharded Runs + Merge

If you need independent shard jobs (e.g. separate PBS submissions), use:

```bash
python3 scripts/pipeline_from_config.py --config configs/pipeline/config_pipeline.json --synthesis-mode sharded --shard-index 0 --shard-count 10
```

After all shards finish, merge to one consolidated store:

```bash
python3 scripts/merge_spectra_shards.py \
  --shard-dir runs/local-dev/outputs/shards \
  --grid-zarr runs/local-dev/outputs/grids/parameter_grid.zarr \
  --output-zarr runs/local-dev/outputs/zarr/synthesized_spectra.zarr
```

### Shard Layout And Chunking

The repository now uses one shared shard-layout rule across the PBS wrappers via `scripts/resolve_shard_layout.py`.

- `SHARD_COUNT` means “split the dataset into this many shards”.
- `ROWS_PER_SHARD` means “target this many rows per shard”.
- `chunk_rows` in pipeline config or synthesis scripts controls Zarr storage chunking, not how many PBS shards/jobs run.

The wrappers resolve the missing value with ceiling division:

```text
rows_per_shard = ceil(row_count / shard_count)
shard_count    = ceil(row_count / rows_per_shard)
```

If both are supplied and `SHARD_COUNT × ROWS_PER_SHARD` is short of the row count, `SHARD_COUNT` wins and `ROWS_PER_SHARD` is raised to cover every row (with a warning). If neither is supplied:

- `examples/gadi/turbospectrum_pipeline_example.pbs` (the single script for both LHS and regular grids) reads `runtime.shard_count` / `runtime.rows_per_shard` from config, or `SHARD_COUNT` / `ROWS_PER_SHARD` from the environment
- in array mode (`qsub -J 0-(N-1)`) the pipeline script infers `SHARD_COUNT=N` from the submitted range and fails if it cannot

You can preview the resolved layout before submitting:

```bash
python3 scripts/resolve_shard_layout.py \
  --zarr-path runs/local-dev/outputs/grids/parameter_grid.zarr \
  --shard-count 10
```

Example output:

```text
ROW_COUNT=15001
ROWS_PER_SHARD=1501
SHARD_COUNT=10
ARRAY_RANGE=0-9
```

For rechunking on PBS, run the wrapper with `bash` on a login node; it submits
init -> an array of `TASKS` -> finalize, chained with `afterok`, all writing into one
final store (`scripts/rechunk_zarr.py`):

```bash
INPUT_ZARR=/g/data/$PROJECT/$USER/your_input.zarr \
OUTPUT_ZARR=/scratch/$PROJECT/$USER/harps2_ml.zarr \
TASKS=10 \
bash examples/gadi/rechunk_array_example.pbs
```

For synthesis array jobs, compute the layout first or set the matching `-J` range yourself:

```bash
python3 scripts/resolve_shard_layout.py \
  --zarr-path runs/local-dev/outputs/grids/parameter_grid.zarr \
  --rows-per-shard 128

qsub -J 0-9 -v CONFIG_PATH=configs/pipeline/config_pipeline.json,SHARD_COUNT=10 examples/gadi/turbospectrum_pipeline_example.pbs

qsub -J 0-9 -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json,SHARD_COUNT=10,WORKERS=32 examples/gadi/turbospectrum_pipeline_example.pbs
```

The array wrappers now log `ROW_COUNT`, `ROWS_PER_SHARD`, `SHARD_COUNT`, and `ARRAY_RANGE` so it is obvious how the grid is being split before any synthesis work starts.

### Legacy split scripts (optional)

Manual split scripts are still present for backward compatibility:
- `scripts/generate_grid.py`
- `scripts/interpolate_models.sh`
- `scripts/synthesize_spectra.sh`

Use them only if you explicitly need manual phase-by-phase execution.

## Testing

Run the full local test suite before submitting large jobs:

```bash
python3 -m pytest tests/ -v
```

All tests are self-contained, use temporary directories, and require no external data downloads. Dependencies: `pytest`, `numpy`, `zarr`.

### Test coverage by capability

| Capability                       | Test file(s)                                                 |
|----------------------------------|--------------------------------------------------------------|
| Grid generation (regular + LHS)  | `test_grid_generation.py`                                    |
| ML sampling & abundance bounds   | `test_grid_generation.py`, `test_nlte_ascii_departures.py`   |
| Sampling dispatch, vmicro & MARCS bounds | `test_sampling_dispatch.py`                          |
| Spectrum output parsing          | `test_spectrum_output.py`, `test_spectrum_reconstruction.py`  |
| Continuum reconstruction         | `test_spectrum_reconstruction.py`                            |
| Flux/Intensity mode extraction   | `test_spectrum_reconstruction.py`                            |
| Flux metadata inference          | `test_spectrum_reconstruction.py`                            |
| NLTE departure handling (ASCII)  | `test_nlte_ascii_departures.py`, `test_nlte_multi_species.py`, `test_nlte_interpolated_atmospheres.py` |
| Element abundances as [X/Fe]     | `test_relative_abundances.py`                                |
| Shard merging                    | `test_merge_spectra_shards.py`                               |
| Dataset validation               | `test_validate_dataset.py`                                   |
| Shard completeness checking      | `test_validate_dataset.py`                                   |
| Provenance hashing & contract    | `test_provenance_contract.py`                                |
| Lazy spectrum lookup (Zarr)      | `test_lazy_spectrum_loader.py`                               |
| JAX dataloader (splits, stats)   | `test_jax_spectra_dataloader.py`                             |
| Shard layout resolution          | `test_shard_layout.py`                                       |
| Linelist expansion & validation  | `test_linelist_expansion.py`                                 |
| Mu sampling (Intensity mode)     | `test_mu_sampling.py`                                        |
| Fail-fast early abort            | `test_fail_fast_tracker.py`                                  |
| Task identity & parameter hashes | `test_synthesis_task_identity.py`                            |
| Config path normalization        | `test_turbospectrum_config_paths.py`                         |
| Log excerpt extraction           | `test_turbospectrum_logging.py`                              |
| Turbulence parameter persistence | `test_turbulence_parameter_persistence.py`                   |
| Worker count & memory limits     | `test_worker_count.py`                                       |
| Pipeline config & retry logic    | `test_pipeline_from_config.py`                               |
| Regular grid array preparation   | `test_regular_grid_array_prepare.py`                         |
| Regular grid validation          | `test_regular_grid_validation.py`                            |

### Running specific test groups

```bash
# Grid and sampling only
python3 -m pytest tests/test_grid_generation.py tests/test_nlte_ascii_departures.py -v

# Output parsing and validation
python3 -m pytest tests/test_spectrum_reconstruction.py tests/test_validate_dataset.py tests/test_provenance_contract.py -v

# Data loading (lazy + JAX)
python3 -m pytest tests/test_lazy_spectrum_loader.py tests/test_jax_spectra_dataloader.py -v

# HPC layout and sharding
python3 -m pytest tests/test_shard_layout.py tests/test_merge_spectra_shards.py -v
```

### Pipeline smoke tests

For integration-level validation (config parsing, grid generation, optional single-shard synthesis):

```bash
./scripts/test_pipeline_local.sh \
  --config configs/pipeline/config_pipeline.json

# Include one-shard synthesis + dataset validation:
./scripts/test_pipeline_local.sh \
  --config configs/pipeline/config_pipeline.json \
  --with-synthesis --keep
```

On Gadi:

```bash
qsub examples/gadi/test_pipeline_gadi.pbs
# or with overrides:
qsub -v PROJECT=<project>,MAMBA_ENV_NAME=astro,CONFIG_PATH=configs/pipeline/config_pipeline.json examples/gadi/test_pipeline_gadi.pbs
```

## HPC on other clusters

The PBS scripts in `examples/gadi/` add Gadi conveniences (jobfs staging, locking, resume bookkeeping), but the
pipeline itself is three scheduler-agnostic commands. Any scheduler that can run an array job and a dependent
job can drive it:

```bash
CFG=configs/pipeline/my_grid.json; N=100        # N shards
# 1. grid only (once)
python scripts/pipeline_from_config.py --config $CFG --skip-synthesis
# 2. one task per shard, i = 0..N-1 (independent and idempotent; rerun any that failed)
python scripts/pipeline_from_config.py --config $CFG --skip-grid --synthesis-mode sharded --shard-index $i --shard-count $N
# 3. after all shards: validate + merge
python scripts/validate_dataset.py --shard-dir <run_root>/outputs/shards --expected-shards $N   # completeness / wavelength / NaN
python scripts/merge_spectra_shards.py --shard-dir <run_root>/outputs/shards \
    --grid-zarr <run_root>/outputs/grids/parameter_grid.zarr --output-zarr <run_root>/outputs/zarr/synthesized_spectra.zarr
```

A Slurm sketch (untested; adapt account/partition/time):

```bash
grid=$(sbatch --parsable --wrap "python scripts/pipeline_from_config.py --config $CFG --skip-synthesis")
shards=$(sbatch --parsable --dependency=afterok:$grid --array=0-$((N-1)) --cpus-per-task=32 \
  --wrap "python scripts/pipeline_from_config.py --config $CFG --skip-grid --synthesis-mode sharded --shard-index \$SLURM_ARRAY_TASK_ID --shard-count $N --workers 32")
sbatch --dependency=afterany:$shards --wrap "python scripts/merge_spectra_shards.py ..."
```

Set `OMP_NUM_THREADS=1` (and the MKL/OpenBLAS equivalents) in each task; parallelism comes from shards and
`--workers`, not threads. Read `SYSTEM_RULES.md` and `FAILURE_MODES.md` before a large run. Contributions of tested
Slurm/SGE templates are welcome.

### Gadi (NCI) site notes

The PBS scripts carry no project, queue, storage or mail directives. Pass them with
`qsub -P <project> -q normal -l storage=scratch/<project>+gdata/<project> ...`, or export
`PROJECT`/`QUEUE`/`STORAGE`/`MAIL` and use `scripts/submit_pipeline.sh`, which adds them to all three chained jobs.

## Main Gadi Synthesis (PBS)

For an array-mode run, submit grid -> shard array -> finalize as one chain from a
login node (finalize runs `afterany`, so it merges whatever finished and exits 3 if
the merge is partial; resubmitting fills in only the missing shards):

```bash
scripts/submit_pipeline.sh configs/pipeline/config_harps_ml.json 500 RUN_ROOT=/scratch/$PROJECT/$USER/harps,WORKERS=48
DRY_RUN=1 scripts/submit_pipeline.sh ...   # print the qsub commands only
```

For long sharded production runs as a single job (worker pool), use:

```bash
qsub examples/gadi/turbospectrum_pipeline_example.pbs
```

Common overrides:

```bash
qsub -v MAMBA_ENV_NAME=astro,CONFIG_PATH=configs/pipeline/config_pipeline.json,RUN_ROOT=/scratch/$PROJECT/$USER/turbospec,WORKERS=16,ROWS_PER_SHARD=32 examples/gadi/turbospectrum_pipeline_example.pbs
```

Post-processing tuning overrides (optional):

```bash
qsub -v WORKERS=32,VALIDATE_WORKERS=32,MERGE_CHUNK_ROWS=128 examples/gadi/turbospectrum_pipeline_example.pbs
```

Optional early-abort safety:

```bash
qsub -v CONSECUTIVE_FAILURE_ABORT_THRESHOLD=3 examples/gadi/turbospectrum_pipeline_example.pbs
```

Behavior summary:
- uses the one-config pipeline (`pipeline_from_config.py --synthesis-mode sharded`) for shard generation
- reads default grid/shard/merged output paths from `outputs` in the pipeline config
- uses `RUN_ROOT` for queue state/log/tmp directories (and as a fallback when output paths are missing)
- validates shards (`scripts/shard_status.py` + `scripts/validate_dataset.py`) before merge; a failed validation aborts unless `ALLOW_PARTIAL_MERGE=1` (the default)
- exit status: `0` complete merge, `3` partial merge written (`missing_models > 0`, shards kept for the next resume), `1` error
- rows whose synthesis failed are dropped from the merge by default and recorded (`dropped_global_index`, `dropped_failed_rows`, `dropped_status_counts` attrs); this does not make the merge partial. Resume still retries them. `DROP_FAILED_ROWS=0` rejects shards with failed rows instead
- preserves valid shard outputs across reruns and resumes only the missing shard IDs on later submissions
- defaults to `ROWS_PER_SHARD=128` unless `SHARD_COUNT` or `ROWS_PER_SHARD` is set in the environment or `runtime`
- for large grids, set `ROWS_PER_SHARD` or `runtime.rows_per_shard` to reduce per-shard startup overhead
- a shard is reused on resume only if its `input_hash` (config + grid + linelist/atmosphere content) matches; changed inputs are recomputed
- use `FORCE_RESTART=1` only when you want to discard the grid, prior shard outputs and the merged store and start again from scratch

## Regular-grid Gadi Synthesis (PBS)

Regular (Cartesian) grids use the **same** `examples/gadi/turbospectrum_pipeline_example.pbs` as LHS/ML
grids — the grid type lives in the config (`grid.sampling: "grid"` with a `grid.axes` block),
not in the script name. There is no separate regular-grid PBS script. Just point
`CONFIG_PATH` at a regular-grid config:

```bash
qsub -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json examples/gadi/turbospectrum_pipeline_example.pbs
```

Single-job chunked run:

```bash
qsub -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json,ROWS_PER_SHARD=128,WORKERS=32 examples/gadi/turbospectrum_pipeline_example.pbs
```

PBS array synthesis:

```bash
qsub -J 0-511 -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json,ROWS_PER_SHARD=128,WORKERS=32 examples/gadi/turbospectrum_pipeline_example.pbs
```

Finalize/merge after the array completes:

```bash
qsub -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json,FINALIZE_ONLY=1 examples/gadi/turbospectrum_pipeline_example.pbs
```

Generate the grid only (no synthesis/merge), e.g. to inspect it before a large run:

```bash
qsub -v CONFIG_PATH=configs/pipeline/config_regular_grid.example.json,SKIP_SYNTHESIS=1 examples/gadi/turbospectrum_pipeline_example.pbs
```

Behavior summary:
- reads `runtime.shard_count` / `runtime.rows_per_shard` from the config (env `SHARD_COUNT` / `ROWS_PER_SHARD` override)
- in array mode, the first task to acquire the grid-preparation lock generates the grid once and the others wait for it before starting synthesis (any task can be the preparer — it does not have to be task `0`)
- array tasks beyond the true shard count exit cleanly, so it is safe to submit a slightly oversized `-J` range
- non-array runs support resume/merge in one submission; chunked shards reduce startup overhead and usually improve CPU utilization substantially
- `FINALIZE_ONLY=1` skips synthesis and just validates/merges the shard directory, which is the intended post-array follow-up step
- `SKIP_SYNTHESIS=1` (or `runtime.skip_synthesis: true`) stops after the grid is built
- `AUTO_PRUNE_STALE_SHARDS=1` (opt-in) drops shards whose layout no longer matches the current `SHARD_COUNT` before resuming
- `CONSECUTIVE_FAILURE_ABORT_THRESHOLD=N` aborts the job once `N` shard calculations fail consecutively, writing a stop marker plus summary under `RUN_ROOT`

### Tiny NLTE Regular-grid Gadi Smoke Jobs

For a very small Fe NLTE smoke test on Gadi, using the regular-grid workflow and ASCII departures, use:

```bash
qsub examples/gadi/turbospectrum_regular_grid_nlte_tiny_gadi.pbs
```

Tiny PBS array version:

```bash
qsub examples/gadi/turbospectrum_regular_grid_nlte_tiny_array_gadi.pbs
```

Finalize-only follow-up after the tiny array completes:

```bash
qsub examples/gadi/turbospectrum_regular_grid_nlte_tiny_finalize_gadi.pbs
```

Notes:
- these are thin wrappers that set a few defaults and then `exec` the unified `examples/gadi/turbospectrum_pipeline_example.pbs`
- these wrappers default to `configs/pipeline/config_regular_grid_nlte_fe_tiny_gadi.json`
- the tiny config uses 8 grid rows and defaults to `ROWS_PER_SHARD=2`, so the array job intentionally overshoots and lets extra tasks exit cleanly
- outputs default under `/scratch/<PROJECT>/<USER>/Turbospectrum_NLTE_regular_nlte_tiny` unless you override `RUN_ROOT`
- the goal is a quick scheduler and NLTE wiring check, not a science-scale production run

## W&B on Gadi/HPC (MLP)

W&B defaults for `examples/gadi/wandb_agent.pbs` and `examples/gadi/wandb_sync.pbs` are now centralized in:

`configs/training/wandb_hpc.env`

Edit that file once to set:
- `WANDB_PROJECT` / `WANDB_ENTITY` / `WANDB_GROUP` / `WANDB_TAGS`
- `RUN_DIR` (MLP run outputs)
- `WANDB_LOCAL_DIR` (where local W&B files are written)
- `WANDB_SYNC_DIR` (directory used by sync job)

Default local W&B files are easy to find at:

`runs/mlp_wandb/wandb/`

You can still override any setting per job with `qsub -v`.
