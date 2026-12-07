"""Several NLTE species per run through the ASCII departure workflow."""
import os

import numpy as np
import pytest

from scripts.generate_grid import _resolve_ml_sampling
from scripts.nlte_ascii_departures import (
    build_nlte_ascii_selector_columns,
    materialize_nlte_info_with_departure_overrides,
    normalize_nlte_ascii_selectors,
    parse_nlte_info_file,
    selector_from_row,
    selectors_from_row,
)
from scripts.nlte_config import preflight_nlte, resolve_nlte_ascii_cfg
from scripts.run_turbospectrum import (
    TurbospectrumConfig,
    _nlte_ascii_result_fields,
    _resolve_nlte_ascii_runtime_info,
)

STEM = "p5000_g+4.0_m0.0_t01_st_z+0.00_a+0.00_c+0.00_n+0.00_o+0.00_r+0.00_s+0.00"


def _departure(path, abundance):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# parameter 1.0 1.0\n" * 8)
        fh.write(f"{abundance:.3f}\n2\n1\n-5.0\n-4.0\n1.0\n1.0\n")


@pytest.fixture
def setup(tmp_path):
    """Ca and Fe departures for one model; Ca in the base map, Fe only via model_atom."""
    atoms = tmp_path / "atoms"
    fe_atoms = tmp_path / "fe_atoms"
    dep = tmp_path / "dep"
    ca_dir = tmp_path / "ascii_ca"
    fe_dir = tmp_path / "ascii_fe"
    for d in (atoms, fe_atoms, dep, ca_dir, fe_dir):
        d.mkdir()
    (atoms / "atom.ca105b").write_text("ca atom\n")
    (fe_atoms / "atom.fe607a").write_text("fe atom\n")
    (dep / "base_ca.dat").write_text("base\n")
    for a in (6.30, 6.40):
        _departure(ca_dir / f"000001_{STEM}_abu{a:+.3f}.dat", a)
    for a in (7.40, 7.50):
        _departure(fe_dir / f"000002_{STEM}_abu{a:+.3f}.dat", a)
    info = tmp_path / "SPECIES_LTE_NLTE_Ca.dat"
    info.write_text(
        "# path for model atom files     ! don't change this line !\n"
        f"{atoms}/\n#\n"
        "# path for departure files      ! don't change this line !\n"
        f"{dep}/\n#\n"
        "# atomic (N)LTE setup\n"
        "20\t'Ca'\t'nlte'\t'atom.ca105b'\t'base_ca.dat'\t'ascii'\n"
    )
    model = tmp_path / f"{STEM}.mod"
    model.write_text("MARCS\n")
    cfg = [
        {"directory": str(ca_dir), "species": "Ca", "abundance_column": "a", "solar_abundance": 6.30,
         "match": "exact"},
        {"directory": str(fe_dir), "species": "Fe", "model_atom": str(fe_atoms / "atom.fe607a")},
    ]
    return {"tmp": tmp_path, "info": str(info), "model": str(model), "cfg": cfg,
            "ca_dir": str(ca_dir), "fe_dir": str(fe_dir), "fe_atom": str(fe_atoms / "atom.fe607a")}


def test_selectors_accept_a_list_and_reject_duplicates(setup):
    selectors = normalize_nlte_ascii_selectors(setup["cfg"])
    assert [s.species for s in selectors] == ["Ca", "Fe"]
    assert selectors[1].model_atom == setup["fe_atom"]
    assert normalize_nlte_ascii_selectors(setup["cfg"][0])[0].species == "Ca"
    assert normalize_nlte_ascii_selectors({}) == []
    with pytest.raises(ValueError, match="more than once"):
        normalize_nlte_ascii_selectors([setup["cfg"][0], dict(setup["cfg"][0])])


def test_model_atom_must_exist(setup):
    bad = dict(setup["cfg"][1], model_atom=str(setup["tmp"] / "missing.atom"))
    with pytest.raises(FileNotFoundError, match="model atom"):
        normalize_nlte_ascii_selectors([bad])


def test_row_columns_round_trip_several_species(setup):
    selectors = normalize_nlte_ascii_selectors(setup["cfg"])
    columns = build_nlte_ascii_selector_columns(3, selectors)
    assert columns["nlte_ascii_departure_species"].tolist() == ["Ca;Fe"] * 3
    assert columns["nlte_ascii_solar_abundance"][0] == "6.3;auto"
    row = {k: v[0] for k, v in columns.items()}
    assert selectors_from_row(row) == selectors
    with pytest.raises(ValueError, match="several NLTE species"):
        selector_from_row(row)


def test_single_species_columns_keep_their_schema(setup):
    selectors = normalize_nlte_ascii_selectors(setup["cfg"][:1])
    columns = build_nlte_ascii_selector_columns(2, selectors)
    assert columns["nlte_ascii_solar_abundance"].dtype == np.float64
    assert "nlte_ascii_model_atom" not in columns
    row = {k: v[0] for k, v in columns.items()}
    assert selectors_from_row(row) == selectors
    assert selector_from_row(row) == selectors[0]


def test_species_map_puts_every_override_in_nlte(setup):
    ca, fe = normalize_nlte_ascii_selectors(setup["cfg"])
    ca_file = os.path.join(setup["ca_dir"], f"000001_{STEM}_abu+6.300.dat")
    fe_file = os.path.join(setup["fe_dir"], f"000002_{STEM}_abu+7.500.dat")
    info = materialize_nlte_info_with_departure_overrides(
        base_info_path=setup["info"], overrides=[(ca, ca_file), (fe, fe_file)],
        output_root=str(setup["tmp"] / "runtime"),
    )
    atom_dir, dep_dir, entries = parse_nlte_info_file(info)
    by_z = {e.atomic_number: e for e in entries}
    assert set(by_z) == {20, 26}
    for z, atom in ((20, "atom.ca105b"), (26, "atom.fe607a")):
        assert by_z[z].nlte_flag == "nlte" and by_z[z].bin_flag == "ascii"
        assert by_z[z].model_atom_file == atom
        assert os.path.isfile(os.path.join(atom_dir, atom))
        assert os.path.isfile(os.path.join(dep_dir, by_z[z].departure_file))
    assert "_abu+7.500" in by_z[26].departure_file
    # Cached and complete: a second call returns the same file.
    again = materialize_nlte_info_with_departure_overrides(
        base_info_path=setup["info"], overrides=[(ca, ca_file), (fe, fe_file)],
        output_root=str(setup["tmp"] / "runtime"),
    )
    assert again == info


def test_species_missing_from_map_without_atom_is_an_error(setup):
    cfg = [setup["cfg"][0], {k: v for k, v in setup["cfg"][1].items() if k != "model_atom"}]
    ca, fe = normalize_nlte_ascii_selectors(cfg)
    with pytest.raises(KeyError, match="model_atom"):
        materialize_nlte_info_with_departure_overrides(
            base_info_path=setup["info"],
            overrides=[(ca, os.path.join(setup["ca_dir"], f"000001_{STEM}_abu+6.300.dat")),
                       (fe, os.path.join(setup["fe_dir"], f"000002_{STEM}_abu+7.500.dat"))],
            output_root=str(setup["tmp"] / "runtime"),
        )


def test_runtime_info_selects_one_file_per_species(setup):
    columns = build_nlte_ascii_selector_columns(1, normalize_nlte_ascii_selectors(setup["cfg"]))
    params = {"feh": -0.1, "a": 0.2, **{k: v[0] for k, v in columns.items()}}
    config = TurbospectrumConfig(project_root=str(setup["tmp"]), nlte=True, nlte_info_file=setup["info"],
                                 tmp_dir=str(setup["tmp"] / "runtime"))
    info = _resolve_nlte_ascii_runtime_info(params=params, config=config, model_input_path=setup["model"])
    assert [i["species"] for i in info["species_info"]] == ["Ca", "Fe"]
    ca, fe = info["species_info"]
    assert ca["target_abundance"] == pytest.approx(6.40)  # 6.30 - 0.1 + 0.2
    assert ca["departure_file_abundance"] == pytest.approx(6.40)
    assert fe["target_abundance"] == pytest.approx(7.41)  # Magg 7.51 - 0.1, nearest file 7.40
    assert fe["matched_abundance"] == pytest.approx(7.40)
    assert info["species"] == "Ca"  # first species also at the top level
    fields = _nlte_ascii_result_fields(info)
    assert fields["nlte_ascii_species"] == "Ca;Fe"
    assert fields["nlte_ascii_departure_file_abundance"] == "+6.400;+7.400"
    _, _, entries = parse_nlte_info_file(info["nlte_info_file"])
    assert {e.atomic_number for e in entries if e.nlte_flag == "nlte"} == {20, 26}


def test_ml_sampling_writes_joined_columns(setup):
    columns = _resolve_ml_sampling(
        {
            "num_samples": 3,
            "bounds": {"teff": {"min": 4000, "max": 4500}, "logg": {"min": 1.0, "max": 2.0},
                       "feh": {"min": -1.0, "max": 0.0}},
            "turbvel": "01",
            "t_value_options": ["01"],
            "abundances": {k: "+0.00" for k in "acnors"},
            "synthesis": {"lam_min": 4000.0, "lam_max": 5000.0, "lam_step": 0.1, "output_mode": "Flux"},
            "nlte_ascii_departures": setup["cfg"],
        },
        rng=np.random.default_rng(1),
    )
    assert columns["nlte_ascii_departure_species"].tolist() == ["Ca;Fe"] * 3


def test_preflight_checks_every_species(setup):
    assert resolve_nlte_ascii_cfg(None, setup["cfg"]) == setup["cfg"]
    assert preflight_nlte(project_root=str(setup["tmp"]), enabled=True, nlte_ascii_cfg=setup["cfg"]) == []
    bad = [setup["cfg"][0], dict(setup["cfg"][1], directory=str(setup["tmp"] / "nope"))]
    problems = preflight_nlte(project_root=str(setup["tmp"]), enabled=True, nlte_ascii_cfg=bad)
    assert any("nope" in p for p in problems)


def _runtime(setup, cfg, **row):
    columns = build_nlte_ascii_selector_columns(1, normalize_nlte_ascii_selectors(cfg))
    params = {"feh": -0.1, "a": 0.2, **row, **{k: v[0] for k, v in columns.items()}}
    config = TurbospectrumConfig(project_root=str(setup["tmp"]), nlte=True, nlte_info_file=setup["info"],
                                 tmp_dir=str(setup["tmp"] / "runtime"))
    return _resolve_nlte_ascii_runtime_info(params=params, config=config, model_input_path=setup["model"])


def test_without_tolerance_the_star_takes_the_file_abundance(setup):
    fe = _runtime(setup, setup["cfg"])["species_info"][1]
    assert fe["applied_abundance"] == pytest.approx(7.40)  # file's, not the star's 7.41


def test_tolerance_keeps_the_star_abundance(setup):
    cfg = [setup["cfg"][0], dict(setup["cfg"][1], abundance_tolerance=0.02)]
    info = _runtime(setup, cfg)
    fe = info["species_info"][1]
    assert fe["applied_abundance"] == pytest.approx(7.41)
    assert fe["departure_file_abundance"] == pytest.approx(7.40)
    assert _nlte_ascii_result_fields(info)["nlte_ascii_applied_abundance"] == "+6.400;+7.410"
    # bsyn stops unless the departure file's abundance equals the star's (to 1e-4 dex), so it reads a
    # copy relabelled 7.41 with the same coefficients; the source file is left alone.
    _, dep_dir, entries = parse_nlte_info_file(info["nlte_info_file"])
    fe_entry = next(e for e in entries if e.atomic_number == 26)
    staged = os.path.realpath(os.path.join(dep_dir, fe_entry.departure_file))
    staged_lines = open(staged).read().splitlines()
    source_lines = open(fe["departure_file"]).read().splitlines()
    assert staged_lines[8] == "7.4100" and source_lines[8] == "7.400"
    assert staged_lines[:8] + staged_lines[9:] == source_lines[:8] + source_lines[9:]
    assert fe["abundance_relabelled"] and not info["species_info"][0]["abundance_relabelled"]
    row ={k: v[0] for k, v in build_nlte_ascii_selector_columns(1, normalize_nlte_ascii_selectors(cfg)).items()}
    assert [s.abundance_tolerance for s in selectors_from_row(row)] == [None, 0.02]


def test_tolerance_rejects_a_distant_file(setup):
    cfg = [dict(setup["cfg"][1], abundance_tolerance=0.02)]
    with pytest.raises(ValueError, match="abundance_tolerance"):
        _runtime(setup, cfg, feh=-0.5)  # star 7.01, nearest file 7.40


def test_single_species_tolerance_column_is_float(setup):
    cfg = dict(setup["cfg"][1], abundance_tolerance=0.02)
    columns = build_nlte_ascii_selector_columns(2, normalize_nlte_ascii_selectors(cfg))
    assert columns["nlte_ascii_abundance_tolerance"].dtype == np.float64
    row = {k: v[0] for k, v in columns.items()}
    assert selector_from_row(row).abundance_tolerance == pytest.approx(0.02)


def _without_fe_files(setup):
    for f in os.listdir(setup["fe_dir"]):
        os.remove(os.path.join(setup["fe_dir"], f))


def test_missing_departures_fail_the_star_by_default(setup):
    _without_fe_files(setup)
    with pytest.raises(FileNotFoundError, match="No NLTE ASCII departure files"):
        _runtime(setup, setup["cfg"])


def test_missing_departures_lte_computes_that_species_in_lte(setup):
    _without_fe_files(setup)
    cfg = [setup["cfg"][0], dict(setup["cfg"][1], missing_departures="lte")]
    info = _runtime(setup, cfg)
    ca, fe = info["species_info"]
    assert ca["mode"] == "nlte" and fe["mode"] == "lte"
    assert info["lte_fallback"] == 2  # bit 1: Fe, the second species
    _, _, entries = parse_nlte_info_file(info["nlte_info_file"])
    by_z = {e.atomic_number: e for e in entries}
    assert by_z[20].nlte_flag == "nlte" and 26 not in by_z  # Fe not in the base map: bsyn's default, LTE
    fields = _nlte_ascii_result_fields(info)
    assert fields["nlte_ascii_mode"] == "nlte;lte"


def test_missing_departures_lte_overrides_an_nlte_entry_in_the_base_map(setup):
    _without_fe_files(setup)
    for f in os.listdir(setup["ca_dir"]):
        os.remove(os.path.join(setup["ca_dir"], f))
    cfg = [dict(setup["cfg"][0], missing_departures="lte"), dict(setup["cfg"][1], missing_departures="lte")]
    info = _runtime(setup, cfg)
    assert info["lte_fallback"] == 3
    _, _, entries = parse_nlte_info_file(info["nlte_info_file"])
    assert {e.atomic_number: e.nlte_flag for e in entries} == {20: "lte"}


def test_missing_departures_option_round_trips_and_is_validated(setup):
    cfg = [setup["cfg"][0], dict(setup["cfg"][1], missing_departures="lte")]
    selectors = normalize_nlte_ascii_selectors(cfg)
    assert [s.missing_departures for s in selectors] == ["error", "lte"]
    row = {k: v[0] for k, v in build_nlte_ascii_selector_columns(1, selectors).items()}
    assert selectors_from_row(row) == selectors
    with pytest.raises(ValueError, match="missing_departures"):
        normalize_nlte_ascii_selectors([dict(setup["cfg"][0], missing_departures="skip")])
