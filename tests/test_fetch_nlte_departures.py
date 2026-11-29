"""Streaming NLTE departure extraction must match the seek-based exporter byte for byte."""
from __future__ import annotations

import dataclasses
import os
import struct
import zipfile

import numpy as np
import pytest

from scripts import fetch_nlte_departures as fetch
from scripts.export_nlte_grid_ascii import export_all, parse_nlte_model_list

MODELS = [
    # id, teff, logg, feh
    ("p5000_g+4.0_m0.0_t01_st_z-1.00_a+0.40_c+0.00_n+0.00_o+0.40_r+0.00_s+0.00", 5000, 4.0, -1.0),
    ("p5000_g+4.0_m0.0_t02_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00", 5000, 4.0, 0.0),
    ("s5500_g+2.0_m1.0_t02_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00", 5500, 2.0, 0.0),
    ("p6000_g+4.5_m0.0_t01_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00", 6000, 4.5, 0.0),
]
NDEP, NK = 5, 3


def _write_grid(tmp_path):
    rng = np.random.default_rng(0)
    grid = tmp_path / "NLTEgrid4TS_Fe_MARCS_test.bin"
    aux = tmp_path / "auxData_Fe_MARCS_test.dat"
    lines = ["#atmos ID, Teff, logg, [Fe/H], [alpha/Fe], mass, Vturb, A(X), pointer"]
    with open(grid, "wb") as fh:
        fh.write(b"header".ljust(1000))
        for model_id, teff, logg, feh in MODELS:
            pointer = fh.tell() + 1
            fh.write(model_id.encode().ljust(500))
            fh.write(struct.pack("<ii", NDEP, NK))
            fh.write(np.logspace(-5, 1, NDEP).astype("<f8").tobytes())
            fh.write(rng.uniform(0.5, 1.5, NDEP * NK).astype("<f8").tobytes())
            lines.append(f"'{model_id}'\t{teff}\t{logg}\t{feh}\t0.0\t0.0\t1.0\t{7.5 + feh:.4f}\t{pointer}")
    aux.write_text("\n".join(lines) + "\n")
    return grid, aux


def _zip(grid, method):
    path = str(grid) + ".zip"
    with zipfile.ZipFile(path, "w", compression=method) as zf:
        zf.write(grid, arcname=os.path.basename(grid))
    return path


def _reference(grid, aux, tmp_path):
    ref_dir = tmp_path / "ref"
    export_all(str(grid), str(aux), str(ref_dir))
    # export_all names by list position; compare by content keyed on model id.
    return {name.split("_", 1)[1]: (ref_dir / name).read_bytes() for name in os.listdir(ref_dir)}


@pytest.mark.parametrize("kind", ["bin", "deflate-zip", "stored-zip", "file-url"])
def test_stream_matches_exporter(tmp_path, kind):
    grid, aux = _write_grid(tmp_path)
    source = {
        "bin": str(grid),
        "deflate-zip": _zip(grid, zipfile.ZIP_DEFLATED),
        "stored-zip": _zip(grid, zipfile.ZIP_STORED),
        "file-url": "file://" + _zip(grid, zipfile.ZIP_DEFLATED),
    }[kind]
    entries = parse_nlte_model_list(str(aux))
    out = tmp_path / "out"
    assert fetch.extract(source, entries, str(out), log=lambda *a: None) == len(MODELS)

    got = {name.split("_", 1)[1]: (out / name).read_bytes() for name in os.listdir(out)}
    assert got == _reference(grid, aux, tmp_path)


def test_box_selection_and_early_stop(tmp_path):
    grid, aux = _write_grid(tmp_path)
    entries = parse_nlte_model_list(str(aux))
    chosen = fetch.select_models(entries, teff=(5000, 5000), logg=(4.0, 4.5), turb=["1"])
    assert [e.id_model for e in chosen] == [MODELS[0][0]]
    assert len(fetch.select_models(entries, geometry=["s"])) == 1
    exact = fetch.select_models(entries, teff=fetch.parse_range("5000,6000"), logg=fetch.parse_range("4.0,4.5"))
    assert [e.teff for e in exact] == [5000, 5000, 6000]

    # Truncate the grid right after the second record: selecting only the first two must
    # still work, because the stream stops after the last selected record.
    second_end = entries[2].pointer - 1
    truncated = tmp_path / "truncated.bin"
    truncated.write_bytes(grid.read_bytes()[:second_end])
    out = tmp_path / "out"
    assert fetch.extract(str(truncated), entries[:2], str(out), log=lambda *a: None) == 2
    # Rerun skips existing files and reads nothing.
    assert fetch.extract(str(truncated), entries[:2], str(out), log=lambda *a: None) == 0


def test_wrong_pointer_is_rejected(tmp_path):
    grid, aux = _write_grid(tmp_path)
    entries = parse_nlte_model_list(str(aux))
    bad = dataclasses.replace(entries[1], pointer=entries[1].pointer + 8)
    with pytest.raises(ValueError):
        fetch.extract(str(grid), [bad], str(tmp_path / "out"), log=lambda *a: None)


def test_output_names_are_found_by_the_pipeline_matcher(tmp_path):
    from scripts.nlte_ascii_departures import select_departure_file

    grid, aux = _write_grid(tmp_path)
    entries = parse_nlte_model_list(str(aux))
    out = tmp_path / "out"
    fetch.extract(str(grid), entries, str(out), log=lambda *a: None)
    hit = select_departure_file(directory=str(out), model_stem=MODELS[0][0], abundance=6.49, match="nearest")
    assert os.path.basename(hit.path) == fetch.output_name(entries[0])
    assert abs(hit.abundance - 6.5) < 1e-9
