"""NLTE on interpolated MARCS atmospheres: departures interpolated over the 8 bracket corners."""
import itertools
import os

import numpy as np
import pytest

from scripts.nlte_ascii_departures import (
    build_nlte_ascii_selector_columns,
    interpolate_bracket_departures,
    normalize_nlte_ascii_selector,
    normalize_nlte_ascii_selectors,
    parse_nlte_info_file,
    read_departure_ascii,
    read_interpolated_model_log_tau,
    selectors_from_row,
)
from scripts.read_nlte_grid import write_departures_for_ts
from scripts.run_turbospectrum import TurbospectrumConfig, _resolve_nlte_ascii_runtime_info

NDEP, NLEV = 3, 2
TEFF, LOGG, FEH = (5000, 5250), (4.0, 4.5), (-1.0, -0.5)
MODEL_TAU = ["-5.0000", "-1.0000", "1.0000"]


def stem(t, g, z):
    return f"p{t}_g{g:+.1f}_m0.0_t02_st_z{z:+.2f}_a+0.40_c+0.00_n+0.00_o+0.40_r+0.00_s+0.00"


def b_value(t, g, z, a):
    """Departures linear in every parameter, so trilinear + abundance interpolation reproduce them exactly."""
    return 1.0 + 1e-4 * (t - 5000) + 0.2 * (g - 4.0) + 0.3 * (z + 1.0) + 0.5 * (a - 6.0)


def write_corner(directory, t, g, z, a, idx):
    depart = np.array([[b_value(t, g, z, a) * (1 + 0.1 * lev) + 0.01 * k for k in range(NDEP)] for lev in range(NLEV)])
    tau = np.array([-5.0003, -1.0, 1.0001])  # a slightly different depth scale, as published grids have
    write_departures_for_ts(os.path.join(directory, f"{idx:06d}_{stem(t, g, z)}_abu{a:+.3f}.dat"), tau, depart, a)


def write_marcs(path, log_tau5):
    rows = "".join(f"  {k + 1:2d} {t} {t}  0.0E+00  5000.0  1.0E+00  1.0E+04  0.0E+00  0.0E+00\n" for k, t in enumerate(log_tau5))
    path.write_text(" k lgTauR  lgTau5    Depth     T        Pe          Pg         Prad       Pturb\n" + rows + "Lgr\n")


def expected(t, g, z, a):
    return np.array([[b_value(t, g, z, a) * (1 + 0.1 * lev) + 0.01 * k for lev in range(NLEV)] for k in range(NDEP)])


def corners():
    return [(t, g, z) for t in TEFF for g in LOGG for z in FEH]  # Teff-major, then logg, then [Fe/H]


def weights(t, g, z):
    ft, fg, fz = (t - TEFF[0]) / (TEFF[1] - TEFF[0]), (g - LOGG[0]) / (LOGG[1] - LOGG[0]), (z - FEH[0]) / (FEH[1] - FEH[0])
    return [(ft if it else 1 - ft) * (fg if ig else 1 - fg) * (fz if iz else 1 - fz)
            for it, ig, iz in itertools.product((0, 1), repeat=3)]


@pytest.fixture
def grid(tmp_path):
    """Ca-like grid: every corner at A = 5.5 .. 6.5 in 0.1 dex; Fe-like grid: one file per corner at 7.50 + z."""
    ca, fe = tmp_path / "ca", tmp_path / "fe"
    ca.mkdir(); fe.mkdir()
    idx = itertools.count(1)
    for t, g, z in corners():
        for k in range(11):
            write_corner(str(ca), t, g, z, round(5.5 + 0.1 * k, 2), next(idx))
        write_corner(str(fe), t, g, z, round(7.50 + z, 2), next(idx))
    return tmp_path


def run(grid, selector, t, g, z, a, *, star_feh=None):
    return interpolate_bracket_departures(
        selector=selector, corner_stems=[stem(*c) for c in corners()], corner_feh=[c[2] for c in corners()],
        weights=weights(t, g, z), target_abundance=a, star_feh=z if star_feh is None else star_feh,
        model_log_tau=MODEL_TAU, output_root=str(grid / "out"), name="Ca_test")


def ca_selector(grid, **kw):
    return normalize_nlte_ascii_selector(directory=str(grid / "ca"), species="Ca", abundance_scale="absolute",
                                         abundance_column="ca", **kw)


def test_trilinear_and_abundance_interpolation_is_exact_for_linear_departures(grid):
    path, info = run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.03)
    abundance, tau, b = read_departure_ascii(path)
    assert abundance == pytest.approx(6.03)
    np.testing.assert_allclose(b, expected(5100.0, 4.3, -0.8, 6.03), rtol=1e-12)
    # depth scale is the interpolated model's, verbatim, so bsyn's tau check passes
    assert open(path).read().splitlines()[11:14] == [" -5.0000", " -1.0000", " 1.0000"]
    assert sum(c["weight"] for c in info) == pytest.approx(1.0)
    # 6.03 lies between the 6.0 and 6.1 files at each corner: 70/30
    assert sorted(round(w, 6) for _, w in info[0]["files"]) == [0.3, 0.7]


def test_same_inputs_give_the_same_cached_file(grid):
    first, _ = run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.03)
    mtime = os.path.getmtime(first)
    second, _ = run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.03)
    assert second == first and os.path.getmtime(second) == mtime
    other, _ = run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.04)
    assert other != first


def test_abundance_outside_a_corner_grid_is_an_error_unless_within_tolerance(grid):
    with pytest.raises(ValueError, match="bracket_abundance='scaled'"):
        run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.55)
    path, info = run(grid, ca_selector(grid, abundance_tolerance=0.06), 5100.0, 4.3, -0.8, 6.55)
    assert read_departure_ascii(path)[0] == pytest.approx(6.55)  # labelled with the star's abundance
    assert all(c["files"][0][0].endswith("abu+6.500.dat") for c in info)


def test_scaled_mode_uses_each_corners_own_metallicity(grid):
    fe = normalize_nlte_ascii_selector(directory=str(grid / "fe"), species="Fe", abundance_column="feh",
                                       solar_abundance=7.51, abundance_tolerance=0.015)
    z = -0.8
    a_star = 7.51 + z
    with pytest.raises(ValueError, match="covers A|cover A"):
        run(grid, fe, 5100.0, 4.3, z, a_star)  # absolute: the z=-1.0 corner only has 6.50
    fe_scaled = normalize_nlte_ascii_selector(directory=str(grid / "fe"), species="Fe", abundance_column="feh",
                                              solar_abundance=7.51, abundance_tolerance=0.015,
                                              bracket_abundance="scaled")
    path, info = run(grid, fe_scaled, 5100.0, 4.3, z, a_star)
    abundance, _, b = read_departure_ascii(path)
    assert abundance == pytest.approx(a_star)
    # each corner used its own file at 7.50 + z_corner; the blend is the departures at z, A = 7.50 + z
    np.testing.assert_allclose(b, expected(5100.0, 4.3, z, 7.50 + z), rtol=1e-12)
    assert {round(c["abundance"] - c_z, 3) for c, c_z in zip(info, [c[2] for c in corners()])} == {round(7.51, 3)}


def test_corners_with_zero_weight_need_no_departures(grid):
    # on the Teff = 5000 face: the four Teff = 5250 corners carry no weight; remove their files (a grid hole)
    for f in os.listdir(grid / "ca"):
        if "p5250_" in f:
            os.remove(grid / "ca" / f)
    path, info = run(grid, ca_selector(grid), 5000.0, 4.3, -0.8, 6.0)
    np.testing.assert_allclose(read_departure_ascii(path)[2], expected(5000.0, 4.3, -0.8, 6.0), rtol=1e-12)
    assert [c["files"] for c in info if c["weight"] == 0.0] == [[]] * 4
    with pytest.raises(FileNotFoundError, match="p5250_"):
        run(grid, ca_selector(grid), 5100.0, 4.3, -0.8, 6.0)


def test_bracket_abundance_round_trips_through_row_columns(grid):
    cfg = [{"directory": str(grid / "ca"), "species": "Ca", "abundance_scale": "absolute", "abundance_column": "ca"},
           {"directory": str(grid / "fe"), "species": "Fe", "abundance_column": "feh", "bracket_abundance": "scaled"}]
    row = {k: v[0] for k, v in build_nlte_ascii_selector_columns(1, normalize_nlte_ascii_selectors(cfg)).items()}
    assert row["nlte_ascii_bracket_abundance"] == "absolute;scaled"
    assert [s.bracket_abundance for s in selectors_from_row(row)] == ["absolute", "scaled"]
    single = build_nlte_ascii_selector_columns(1, normalize_nlte_ascii_selectors(cfg[:1]))
    assert "nlte_ascii_bracket_abundance" not in single  # default keeps the single-species schema
    with pytest.raises(ValueError, match="bracket_abundance"):
        normalize_nlte_ascii_selectors([dict(cfg[0], bracket_abundance="nearest")])


def test_interpolate_with_nlte_is_accepted_by_the_config(tmp_path):
    cfg = TurbospectrumConfig(project_root=str(tmp_path), nlte=True, atmosphere_selection="interpolate")
    assert cfg.atmosphere_selection == "interpolate"


def test_runtime_interpolates_departures_for_an_interpolated_atmosphere(grid):
    atoms, dep = grid / "atoms", grid / "dep"
    atoms.mkdir(); dep.mkdir()
    (atoms / "atom.ca105b").write_text("ca atom\n")
    (dep / "base_ca.dat").write_text("base\n")
    info_file = grid / "SPECIES_LTE_NLTE_Ca.dat"
    info_file.write_text(
        "# path for model atom files     ! don't change this line !\n"
        f"{atoms}/\n#\n"
        "# path for departure files      ! don't change this line !\n"
        f"{dep}/\n#\n"
        "# atomic (N)LTE setup\n"
        "20\t'Ca'\t'nlte'\t'atom.ca105b'\t'base_ca.dat'\t'ascii'\n"
    )
    model = grid / "p5100.0_g+4.300_z-0.800_abcd1234.interp.mod"
    model.write_text("'ppINTERPOL'  3    5000.  4.30 0 0.00\n"
                     + "".join(f"{t} 5000.00 1.0000 4.0000 0.0000 1.0E+00 {t}\n" for t in MODEL_TAU))
    assert read_interpolated_model_log_tau(str(model)) == MODEL_TAU
    for c in corners():  # corner MARCS models: only their depth table is read (the departure tau check)
        write_marcs(grid / f"{stem(*c)}.mod", ["-5.0003", "-1.0000", "1.0001"])
    bracket = {"geom": "p", "node_path": None, "widen": 0, "teff": TEFF, "logg": LOGG, "feh": FEH,
               "paths": [str(grid / f"{stem(*c)}.mod") for c in corners()]}
    columns = build_nlte_ascii_selector_columns(1, ca_selector(grid))
    params = {"teff": 5100.0, "logg": 4.3, "feh": -0.8, "ca": 6.0333, **{k: v[0] for k, v in columns.items()}}
    config = TurbospectrumConfig(project_root=str(grid), nlte=True, nlte_info_file=str(info_file),
                                 tmp_dir=str(grid / "runtime"), atmosphere_selection="interpolate")
    info = _resolve_nlte_ascii_runtime_info(params=params, config=config, model_input_path=str(model),
                                            atm_bracket=bracket)
    item = info["species_info"][0]
    assert item["applied_abundance"] == pytest.approx(6.033)  # rounded as bsyn is handed it ('+0.3f')
    assert len(item["bracket_corners"]) == 8
    _, dep_dir, entries = parse_nlte_info_file(info["nlte_info_file"])
    staged = os.path.realpath(os.path.join(dep_dir, next(e for e in entries if e.atomic_number == 20).departure_file))
    abundance, _, b = read_departure_ascii(staged)
    assert abundance == pytest.approx(6.033)
    np.testing.assert_allclose(b, expected(5100.0, 4.3, -0.8, 6.033), rtol=1e-12)

    # a corner whose departures sit on another depth scale (beyond tau_tolerance_dex) is refused
    write_marcs(grid / f"{stem(*corners()[3])}.mod", ["-5.0003", "-1.0100", "1.0001"])
    with pytest.raises(ValueError, match="another depth scale"):
        _resolve_nlte_ascii_runtime_info(params=dict(params, ca=6.04), config=config, model_input_path=str(model),
                                         atm_bracket=bracket)

    # on a node the "bracket" is that model alone, and the abundance is still interpolated
    node = dict(bracket, node_path=str(grid / f"{stem(*corners()[0])}.mod"), paths=[])
    on_node = dict(params, teff=5000.0, logg=4.0, feh=-1.0, ca=6.05)
    info = _resolve_nlte_ascii_runtime_info(params=on_node, config=config, model_input_path=node["node_path"],
                                            atm_bracket=node)
    item = info["species_info"][0]
    assert [c["weight"] for c in item["bracket_corners"]] == [1.0] + [0.0] * 7
    _, _, b = read_departure_ascii(item["departure_file"])
    np.testing.assert_allclose(b, expected(5000.0, 4.0, -1.0, 6.05), rtol=1e-12)



def test_corner_out_of_range_falls_back_to_lte_when_allowed(grid):
    """A used corner whose abundances stop short of the needed one is a grid edge: an error by default,
    LTE with the flag set under missing_departures='lte'."""
    atoms, dep = grid / "atoms", grid / "dep"
    atoms.mkdir(); dep.mkdir()
    (atoms / "atom.ca105b").write_text("ca atom\n")
    info_file = grid / "SPECIES_LTE_NLTE_Ca.dat"
    info_file.write_text(
        "# path for model atom files     ! don't change this line !\n"
        f"{atoms}/\n#\n"
        "# path for departure files      ! don't change this line !\n"
        f"{dep}/\n#\n"
        "# atomic (N)LTE setup\n"
        "20\t'Ca'\t'nlte'\t'atom.ca105b'\t'none'\t'ascii'\n"
    )
    model = grid / "p5100.0_g+4.300_z-0.800_abcd1234.interp.mod"
    model.write_text("'ppINTERPOL'  3    5000.  4.30 0 0.00\n"
                     + "".join(f"{t} 5000.00 1.0000 4.0000 0.0000 1.0E+00 {t}\n" for t in MODEL_TAU))
    for c in corners():
        write_marcs(grid / f"{stem(*c)}.mod", ["-5.0003", "-1.0000", "1.0001"])
    bracket = {"geom": "p", "node_path": None, "widen": 0, "teff": TEFF, "logg": LOGG, "feh": FEH,
               "paths": [str(grid / f"{stem(*c)}.mod") for c in corners()]}
    config = TurbospectrumConfig(project_root=str(grid), nlte=True, nlte_info_file=str(info_file),
                                 tmp_dir=str(grid / "runtime"), atmosphere_selection="interpolate")

    def run(**selector_extra):
        sel = normalize_nlte_ascii_selectors([dict(directory=str(grid / "ca"), species="Ca", abundance_column="ca",
                                                   abundance_scale="absolute", **selector_extra)])
        columns = build_nlte_ascii_selector_columns(1, sel)
        params = {"teff": 5100.0, "logg": 4.3, "feh": -0.8, "ca": 7.0, **{k: v[0] for k, v in columns.items()}}
        return _resolve_nlte_ascii_runtime_info(params=params, config=config, model_input_path=str(model),
                                                atm_bracket=bracket)

    with pytest.raises(ValueError, match="departures cover"):
        run()
    info = run(missing_departures="lte")
    assert info["species_info"][0]["mode"] == "lte" and info["lte_fallback"] == 1
    _, _, entries = parse_nlte_info_file(info["nlte_info_file"])
    assert [(e.atomic_number, e.nlte_flag) for e in entries] == [(20, "lte")]


def test_non_finite_corner_departures_are_a_hole(grid):
    """A corner file with NaN coefficients (an unconverged model in a published grid) must never reach bsyn:
    DeparturesInvalid (a DeparturesNotFound) by default, LTE with the flag set under missing_departures='lte'."""
    from scripts.nlte_ascii_departures import DeparturesInvalid, DeparturesNotFound

    bad = stem(TEFF[1], LOGG[0], FEH[1])
    for name in os.listdir(grid / "ca"):
        if bad in name:
            a = float(name.split("_abu")[1][:-4])
            depart = np.full((NLEV, NDEP), 1.0)
            depart[1, 0] = np.nan
            write_departures_for_ts(str(grid / "ca" / name), np.array([-5.0003, -1.0, 1.0001]), depart, a)
    assert issubclass(DeparturesInvalid, DeparturesNotFound)
    with pytest.raises(DeparturesInvalid, match="non-finite"):
        run(grid, ca_selector(grid), 5100, 4.3, -0.8, 6.0)

    atoms, dep = grid / "atoms", grid / "dep"
    atoms.mkdir(); dep.mkdir()
    (atoms / "atom.ca105b").write_text("ca atom\n")
    info_file = grid / "SPECIES_LTE_NLTE_Ca.dat"
    info_file.write_text(
        "# path for model atom files     ! don't change this line !\n"
        f"{atoms}/\n#\n"
        "# path for departure files      ! don't change this line !\n"
        f"{dep}/\n#\n"
        "# atomic (N)LTE setup\n"
        "20\t'Ca'\t'nlte'\t'atom.ca105b'\t'none'\t'ascii'\n"
    )
    model = grid / "p5100.0_g+4.300_z-0.800_abcd1234.interp.mod"
    model.write_text("'ppINTERPOL'  3    5000.  4.30 0 0.00\n"
                     + "".join(f"{t} 5000.00 1.0000 4.0000 0.0000 1.0E+00 {t}\n" for t in MODEL_TAU))
    for c in corners():
        write_marcs(grid / f"{stem(*c)}.mod", ["-5.0003", "-1.0000", "1.0001"])
    bracket = {"geom": "p", "node_path": None, "widen": 0, "teff": TEFF, "logg": LOGG, "feh": FEH,
               "paths": [str(grid / f"{stem(*c)}.mod") for c in corners()]}
    config = TurbospectrumConfig(project_root=str(grid), nlte=True, nlte_info_file=str(info_file),
                                 tmp_dir=str(grid / "runtime"), atmosphere_selection="interpolate")
    sel = normalize_nlte_ascii_selectors([dict(directory=str(grid / "ca"), species="Ca", abundance_column="ca",
                                               abundance_scale="absolute", missing_departures="lte")])
    columns = build_nlte_ascii_selector_columns(1, sel)
    params = {"teff": 5100.0, "logg": 4.3, "feh": -0.8, "ca": 6.0, **{k: v[0] for k, v in columns.items()}}
    info = _resolve_nlte_ascii_runtime_info(params=params, config=config, model_input_path=str(model), atm_bracket=bracket)
    assert info["species_info"][0]["mode"] == "lte" and info["lte_fallback"] == 1
    assert "non-finite" in info["species_info"][0]["fallback_reason"]
