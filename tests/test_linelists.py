"""Line-list scanning, "auto" selection, coverage warnings and molecule trimming."""
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import linelists as ll  # noqa: E402


def _block(code, name, waves):
    rows = "".join(f"  {w:.3f}  1.848  0.101  836.274    4.0  1.05E+08 'p' 'd'   0.0    1.0 'x'\n" for w in waves)
    return f"'   {code}            '    1  {len(waves)}\n'{name}'\n{rows}"


def _atomic(path, lo, hi, step=2.0):
    n = int((hi - lo) / step) + 1
    waves = [lo + i * step for i in range(n)]
    path.write_text(_block("26.000", "Fe I", waves[::2]) + _block("20.000", "Ca I", waves[1::2]))


@pytest.fixture
def lldir(tmp_path):
    d = tmp_path / "linelists"
    d.mkdir()
    _atomic(d / "vald_3700_4750.txt", 3700, 4750)
    _atomic(d / "ges_4750_6850_and_8500_8950.txt", 4750, 6850)
    with open(d / "ges_4750_6850_and_8500_8950.txt", "a") as fh:
        fh.write(_block("12.000", "Mg I", [8500 + 2 * i for i in range(226)]))
    _atomic(d / "vald_6850_8000.txt", 6850, 8000)
    (d / "readme_linelist.txt").write_text("not a line list\n")
    mol = d / "molecules"
    mol.mkdir()
    ch = _block("0106.000012", "CH", [4200 + 5 * i for i in range(1000)])
    with zipfile.ZipFile(mol / "12CH.bsyn.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("12CH.bsyn", ch)
        zf.writestr("__MACOSX/._12CH.bsyn", "junk")
    (mol / "FeH.bsyn").write_text(_block("0126.000001", "FeH", [7700 + i for i in range(100)]))
    (d / "obsolete_linelists ").mkdir()  # trailing space, as on the share
    _atomic(d / "obsolete_linelists " / "old_ges.txt", 4750, 6850)
    return d


def test_scan_directory(lldir, tmp_path):
    index = ll.scan_directory(str(lldir), str(tmp_path / "idx.json"))
    names = {os.path.basename(p): i for p, i in index.items()}
    assert set(names) == {"vald_3700_4750.txt", "ges_4750_6850_and_8500_8950.txt", "vald_6850_8000.txt",
                          "12CH.bsyn.zip", "FeH.bsyn"}  # readme and obsolete folder skipped
    assert names["ges_4750_6850_and_8500_8950.txt"]["coverage"] == [[4750.0, 6850.0], [8500.0, 8950.0]]
    assert names["12CH.bsyn.zip"]["kind"] == "molecular" and names["vald_3700_4750.txt"]["kind"] == "atomic"
    # Cached: a second scan reads nothing.
    os.chmod(lldir / "vald_3700_4750.txt", 0)
    try:
        assert ll.scan_directory(str(lldir), str(tmp_path / "idx.json")) == index
    finally:
        os.chmod(lldir / "vald_3700_4750.txt", 0o644)


def test_auto_selection_and_coverage(lldir, tmp_path):
    index = ll.scan_directory(str(lldir))
    pick = ll.select_auto(index, 4600, 4900)
    assert sorted(os.path.basename(p) for p in pick["atomic"]) == ["ges_4750_6850_and_8500_8950.txt", "vald_3700_4750.txt"]
    assert ll.select_auto(index, 8400, 8800)["atomic"] == [str(lldir / "ges_4750_6850_and_8500_8950.txt")]
    # 8400-8500 is not covered by anything here
    (msg,) = ll.coverage_warnings(ll.select_auto(index, 8400, 8800)["atomic"], index, 8400, 8800)
    assert "8400-8500" in msg and "no available atomic list" in msg
    # explicit list missing a file that exists: the hint names it
    (msg,) = ll.coverage_warnings([str(lldir / "ges_4750_6850_and_8500_8950.txt")], index, 6800, 7000)
    assert "6850-7000" in msg and "vald_6850_8000.txt" in msg
    mols = ll.select_auto(index, 7600, 7800, molecules=["feh"])["molecular"]
    assert [os.path.basename(p) for p in mols] == ["FeH.bsyn"]
    assert len(ll.select_auto(index, 7600, 7800, molecules=True)["molecular"]) == 2


def test_overlapping_atomic_lists_are_refused(lldir):
    _atomic(lldir / "ges_old.txt", 5000, 5500)
    with pytest.raises(ValueError, match="both cover"):
        ll.select_auto(ll.scan_directory(str(lldir)), 5100, 5200)


def test_trimmed_copy_from_zip(lldir, tmp_path):
    out = ll.trimmed_copy(str(lldir / "molecules" / "12CH.bsyn.zip"), str(tmp_path / "c"), 5000, 5100)
    (header, name, rows), = list(ll.iter_blocks(open(out)))
    assert header.split()[-1] == "21" and len(rows) == 21          # 5000, 5005, ..., 5100
    assert float(rows[0].split()[0]) == 5000 and float(rows[-1].split()[0]) == 5100
    assert ll.trimmed_copy(str(lldir / "molecules" / "12CH.bsyn.zip"), str(tmp_path / "c"), 5000, 5100) == out
    assert ll.trimmed_copy(str(lldir / "molecules" / "FeH.bsyn"), str(tmp_path / "c"), 5000, 5100) is None


def test_resolve_auto(lldir, tmp_path):
    files, notes = ll.resolve_auto(str(lldir), 7650, 7750, molecules=True, cache_dir=str(tmp_path / "c"))
    assert files[0] == str(lldir / "vald_6850_8000.txt")
    assert len(files) == 3 and all(os.path.isfile(f) for f in files)
    assert any("bsyn reads a copy cut to 7625-7775 A" in n for n in notes)
    with pytest.raises(FileNotFoundError):
        ll.resolve_auto(str(lldir), 12000, 12100, cache_dir=str(tmp_path / "c"))
    assert ll.is_auto("auto") and ll.is_auto(["AUTO"]) and not ll.is_auto(["a.txt"])


def _hlinedata(root):
    (root / "DATA").mkdir(exist_ok=True)
    (root / "DATA" / "Hlinedata").write_text(
        "'01.000000                 '    1   2\n'H I'\n   6562.797     2    3   10.199   12.088    0.710   'H alpha' 5.70E+08\n"
        "   8665.022     3   13   12.088   13.973   -1.810   'Pa 13' 6.31E+08\n")


def test_pipeline_expands_auto_and_warns_on_gaps(lldir, tmp_path, capsys):
    from scripts import pipeline_from_config as pfc

    _hlinedata(tmp_path)
    grid = {"synthesis": {"lam_min": 6800.0, "lam_max": 7000.0}}
    ts = {"project_root": str(tmp_path), "paths": {"linelist_path": str(lldir), "linelist_files": "auto"}}
    pfc._resolve_linelists(ts, {"grid": grid}, cache_fallback=str(tmp_path / "fb"))
    assert sorted(os.path.basename(f) for f in ts["paths"]["linelist_files"]) == [
        "Hlinedata", "ges_4750_6850_and_8500_8950.txt", "vald_6850_8000.txt"]
    assert "molecules" not in ts["paths"] and "hydrogen" not in ts["paths"]
    assert ll.scan_file(str(tmp_path / "DATA" / "Hlinedata"))["hydrogen"]

    ts = {"project_root": str(tmp_path),
          "paths": {"linelist_path": str(lldir), "linelist_files": "auto", "hydrogen": False}}
    pfc._resolve_linelists(ts, {"grid": grid}, cache_fallback=str(tmp_path / "fb"))
    assert not any(f.endswith("Hlinedata") for f in ts["paths"]["linelist_files"])
    capsys.readouterr()

    ts = {"project_root": str(tmp_path),
          "paths": {"linelist_path": str(lldir), "linelist_files": ["ges_4750_6850_and_8500_8950.txt"]}}
    pfc._resolve_linelists(ts, {"grid": grid}, cache_fallback=str(tmp_path / "fb"))
    err = capsys.readouterr().err
    assert "no atomic lines at 6850-7000" in err and "vald_6850_8000.txt" in err
    assert "no hydrogen lines" in err
    assert ts["paths"]["linelist_files"] == ["ges_4750_6850_and_8500_8950.txt"]  # explicit lists untouched

    with pytest.raises(ValueError, match="molecules"):
        pfc._resolve_linelists({"paths": {"linelist_path": str(lldir), "linelist_files": ["x"], "molecules": True}},
                               {"grid": grid}, cache_fallback=str(tmp_path / "fb"))


def test_bare_auto_is_rejected_by_the_engine():
    from scripts.run_turbospectrum import resolve_linelist_paths

    with pytest.raises(FileNotFoundError, match="pipeline_from_config"):
        resolve_linelist_paths("/tmp", ["auto"])


def test_report_explains_every_file(lldir, tmp_path):
    _hlinedata(tmp_path)
    h = str(tmp_path / "DATA" / "Hlinedata")
    files, rep = ll.plan_linelists(str(lldir), 6540, 6600, cache_dir=str(tmp_path / "c"), hydrogen=h)
    by = {r["file"]: r for r in rep["files"]}
    assert by["ges_4750_6850_and_8500_8950.txt"]["used"]
    assert by["ges_4750_6850_and_8500_8950.txt"]["lines_in_window"] == 30      # 6540, 6542, ..., 6598
    assert by["vald_3700_4750.txt"] == {**by["vald_3700_4750.txt"], "used": False, "reason": "no lines in the window"}
    assert by["molecules/12CH.bsyn.zip"]["reason"].startswith("molecules are off")
    hrow = [r for r in rep["files"] if r["kind"] == "hydrogen"][0]
    assert hrow["used"] and hrow["lines_in_window"] == 1 and hrow["path"] == h
    assert rep["bsyn_reads"] == files and rep["warnings"] == []
    assert rep["skipped_folders"] == ["obsolete_linelists "]
    text = "\n".join(ll.format_report(rep))
    assert "YES   hydrogen" in text and "bsyn reads 2 files" in text and "folders not scanned" in text

    # hydrogen deliberately off: not used, and no warning about it
    _, rep = ll.plan_linelists(str(lldir), 6540, 6600, cache_dir=str(tmp_path / "c"), hydrogen=False)
    assert not any(r["kind"] == "hydrogen" for r in rep["files"]) and rep["warnings"] == []

    # explicit list: listed files are used as given; a file that covers the window but is missing is flagged
    _, rep = ll.plan_linelists(str(lldir), 6800, 6900, cache_dir=str(tmp_path / "c"),
                               explicit=[str(lldir / "ges_4750_6850_and_8500_8950.txt")])
    by = {r["file"]: r for r in rep["files"]}
    assert by["ges_4750_6850_and_8500_8950.txt"]["reason"] == "listed in linelist_files"
    assert by["vald_6850_8000.txt"]["reason"] == "not in linelist_files; has lines in the window"
    assert any("6850-6900" in w for w in rep["warnings"]) and any("hydrogen" in w for w in rep["warnings"])


def test_pipeline_saves_the_report(lldir, tmp_path, capsys):
    from scripts import pipeline_from_config as pfc

    _hlinedata(tmp_path)
    ts = {"project_root": str(tmp_path), "paths": {"linelist_path": str(lldir), "linelist_files": "auto"}}
    rep = pfc._resolve_linelists(ts, {"grid": {"synthesis": {"lam_min": 6540.0, "lam_max": 6600.0}}},
                                 cache_fallback=str(tmp_path / "fb"), report_dir=str(tmp_path / "run"))
    out = capsys.readouterr().out
    assert "Line lists for 6540-6600 A" in out and "YES   hydrogen" in out
    saved = (tmp_path / "run" / "linelists_used.txt").read_text()
    assert saved.splitlines()[0] == "Line lists for 6540-6600 A, from linelist_files = \"auto\""
    import json
    assert json.loads((tmp_path / "run" / "linelists_used.json").read_text())["bsyn_reads"] == rep["bsyn_reads"]
