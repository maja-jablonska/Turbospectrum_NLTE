# Tutorials

Executed notebooks. Every output and figure shown was produced by the code above it, on a laptop.

Every spectrum in these tutorials is computed by Turbospectrum; the pipeline is a wrapper around it. If you use
results like these, cite the Turbospectrum papers and the data you used (see [Citing](../../README.md#citing)).

| notebook | what you learn | runtime |
|---|---|---|
| [01_first_grid.ipynb](01_first_grid.ipynb) | Config anatomy, Latin-hypercube vs regular grids, line lists (`"auto"`, hydrogen), what's in the output Zarr store, nearest vs interpolated MARCS atmospheres, fetching one spectrum | ~3 min |
| [02_grid_to_emulator.ipynb](02_grid_to_emulator.ipynb) | Generating a training grid, checking it, converting to the ML layout, JAX dataloaders, training and testing a small MLP emulator | ~12 min |
| [03_nlte_grid.ipynb](03_nlte_grid.ipynb) | Fetching Fe departure coefficients for just your models, what departure coefficients show, LTE vs NLTE on the same grid, Fe I vs Fe II line changes, checks for moved stars and mismatched departure files | ~10 min (first run) |

## Setup (once, from the repository root)

```bash
python -m pip install -r requirements-dev.txt matplotlib jupyter "jax[cpu]"
make -C exec-gf all           # Turbospectrum (needs gfortran)
make -C interpolator          # MARCS model interpolator
./scripts/download_data.sh --atmospheres MARCS --linelists
jupyter lab notebooks/tutorials/
```

The notebooks write their runs to `runs/tutorial01/` and `runs/tutorial02/` (gitignored). Delete those folders
to start fresh.
