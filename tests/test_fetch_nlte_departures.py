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


def test_records_file_selects_models_and_abundances(tmp_path):
    grid, aux = _write_grid(tmp_path)
    entries = parse_nlte_model_list(str(aux))
    rec = tmp_path / "records.txt"
    rec.write_text(
        "# pilot records\n"
        f"'{MODELS[1][0]}' 7.5\n"          # one (model, abundance) pair
        f"{MODELS[2][0]}   # whole model\n"
    )
    chosen = fetch.filter_records(entries, fetch.read_records_file(str(rec)))
    assert [e.id_model for e in chosen] == [MODELS[1][0], MODELS[2][0]]

    rec.write_text(f"{MODELS[1][0]} 7.6\n")  # abundance the index does not have
    with pytest.raises(ValueError, match="not in the aux index"):
        fetch.filter_records(entries, fetch.read_records_file(str(rec)))

    rec.write_text(f"{MODELS[3][0]}\n")
    out = tmp_path / "out"
    assert fetch.main(["Fe", "--grid", str(grid), "--aux", str(aux), "--records", str(rec),
                       "--out", str(out), "--no-atom"]) == 0
    assert [n.split("_", 1)[1] for n in os.listdir(out)] == [fetch.output_name(entries[3]).split("_", 1)[1]]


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


# ----------------------------------------------------------------------------- atoms, species map, setup
def test_pick_model_atom():
    listing = [{"file_name": n} for n in ("atom.o41f", "atom.o41f_ref", "atom.o41j", "readme.txt")]
    assert fetch.pick_model_atom(listing) == "atom.o41f_ref"
    assert fetch.pick_model_atom(listing, "atom.o41j") == "atom.o41j"
    assert fetch.pick_model_atom([{"file_name": "atom.ti503b"}, {"file_name": "old", "is_dir": True}]) == "atom.ti503b"
    with pytest.raises(FileNotFoundError):
        fetch.pick_model_atom(listing, "atom.nope")
    with pytest.raises(ValueError):
        fetch.pick_model_atom([{"file_name": "atom.a"}, {"file_name": "atom.b"}])


def test_pick_marcs_files_ignores_stagger_marcs_names():
    listing = [{"file_name": n} for n in (
        "auxData_O_STAGGER_May-18-2021_marcs_names.txt", "auxData_O_MARCS_May-21-2021.txt",
        "NLTEgrid4TS_O_MARCS_May-21-2021.bin.zip", "NLTEgrid4TS_O_STAGGERmean3D_May-18-2021.bin.zip")]
    assert fetch.pick_marcs_files(listing) == ("NLTEgrid4TS_O_MARCS_May-21-2021.bin.zip",
                                               "auxData_O_MARCS_May-21-2021.txt")


def test_species_map_drives_the_ascii_override(tmp_path):
    """The written species map is accepted by the pipeline's per-star departure override."""
    from scripts.nlte_ascii_departures import (
        materialize_nlte_info_with_departure_override,
        parse_nlte_info_file,
        select_departure_file,
        selector_from_row,
    )

    grid, aux = _write_grid(tmp_path)
    entries = parse_nlte_model_list(str(aux))
    out = tmp_path / "ascii" / "Mg"
    fetch.extract(str(grid), entries, str(out), log=lambda *a: None)
    atom_dir = tmp_path / "atoms"
    atom_dir.mkdir()
    (atom_dir / "atom.mg86b").write_text("x")
    smap = fetch.write_species_map(
        str(tmp_path / "maps" / "SPECIES_LTE_NLTE_Mg.dat"), element="Mg", atom_dir=str(atom_dir),
        atom_file="atom.mg86b", departure_dir=str(out), departure_file=fetch.output_name(entries[0]),
    )
    model_path, dep_path, info = parse_nlte_info_file(smap)
    assert (os.path.normpath(model_path), os.path.normpath(dep_path)) == (str(atom_dir), str(out))
    assert [(e.atomic_number, e.element, e.nlte_flag, e.bin_flag) for e in info] == [(12, "Mg", "nlte", "ascii")]

    selector = selector_from_row({"nlte_ascii_departure_dir": str(out), "nlte_ascii_departure_species": "Mg",
                                  "nlte_ascii_match": "nearest"})
    hit = select_departure_file(directory=str(out), model_stem=MODELS[1][0], abundance=7.5, match="nearest")
    runtime = materialize_nlte_info_with_departure_override(
        base_info_path=smap, selector=selector, departure_file_path=hit.path, output_root=str(tmp_path / "tmp"))
    _, staged_dir, (entry,) = parse_nlte_info_file(runtime)
    assert open(os.path.join(staged_dir, entry.departure_file), "rb").read() == open(hit.path, "rb").read()

    snippet = fetch.config_snippet("Mg", str(out), smap)
    assert '"species": "Mg"' in snippet and '"abundance_column": "mg"' in snippet and smap in snippet


def test_setup_nlte_uses_a_local_grid(tmp_path, monkeypatch):
    from scripts import setup_nlte

    grid, aux = _write_grid(tmp_path)
    el_dir = tmp_path / "grids" / "Fe"
    el_dir.mkdir(parents=True)
    zipped = _zip(grid, zipfile.ZIP_DEFLATED)
    os.replace(zipped, el_dir / "NLTEgrid4TS_Fe_MARCS_test.bin.zip")
    os.replace(aux, el_dir / "auxData_Fe_MARCS_test.dat")
    (el_dir / "auxData_Fe_STAGGERmean3D_test_marcs_names.txt").write_text("decoy")
    assert setup_nlte.local_grid_files(str(tmp_path / "grids"), "Fe")[1].endswith("auxData_Fe_MARCS_test.dat")
    assert setup_nlte.local_grid_files(str(tmp_path / "grids"), "Mg") is None

    calls = []
    monkeypatch.setattr(setup_nlte.fetch, "main", lambda argv: calls.append(list(argv)) or 0)
    rc = setup_nlte.main(["Fe", "--teff", "5000:6000", "--feh", "-1:0", "--grid-dir", str(tmp_path / "grids"),
                          "--dry-run"])
    assert rc == 0
    (argv,) = calls
    assert argv[:3] == ["Fe", "--teff=5000:6000", "--feh=-1:0"] and "--dry-run" in argv
    assert argv[argv.index("--grid") + 1].endswith(".bin.zip")
    # Missing local grid for an element is reported, not silently streamed.
    assert setup_nlte.main(["Mg", "--grid-dir", str(tmp_path / "grids")]) == 1


def test_main_offline_with_local_grid_and_atom(tmp_path, capsys):
    grid, aux = _write_grid(tmp_path)
    atom_dir = tmp_path / "atoms"
    atom_dir.mkdir()
    (atom_dir / "atom.fe607a").write_text("x")
    smap = tmp_path / "SPECIES_LTE_NLTE_Fe.dat"
    rc = fetch.main(["Fe", "--grid", str(grid), "--aux", str(aux), "--teff", "5000", "--feh=-1:0",
                     "--out", str(tmp_path / "out"), "--atom", "atom.fe607a", "--atom-dir", str(atom_dir),
                     "--species-map", str(smap)])
    assert rc == 0
    assert len(os.listdir(tmp_path / "out")) == 2
    assert "'atom.fe607a'" in smap.read_text()
    assert '"nlte_info_file": "%s"' % smap in capsys.readouterr().out
