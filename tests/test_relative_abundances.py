"""Element columns given as [X/Fe] (turbospectrum.abundances.relative)."""
import os
import re

import pytest

from scripts.nlte_ascii_departures import DEFAULT_SOLAR_ABUNDANCE, PERIODIC_TABLE
from scripts.run_turbospectrum import TurbospectrumConfig, _build_abundance_controls

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_solar_table_is_the_one_bsyn_uses():
    """DEFAULT_SOLAR_ABUNDANCE must equal sunabundmagg in makeabund.f (ABUND_SOURCE 'magg')."""
    src = open(os.path.join(REPO, "source", "makeabund.f")).read()
    block = src[src.index("data sunabundmagg /") + len("data sunabundmagg /"):]
    block = block[: block.index("/")]
    values = [float(x) for x in re.findall(r"-?\d+\.\d+", "\n".join(l.split("!")[0] for l in block.splitlines()))]
    assert len(values) == 92
    by_z = {z: k for k, z in PERIODIC_TABLE.items()}
    for z, value in enumerate(values, start=1):
        key = by_z.get(z)
        if key in DEFAULT_SOLAR_ABUNDANCE:
            assert DEFAULT_SOLAR_ABUNDANCE[key] == pytest.approx(value), key


def _block(**kw):
    return dict(line.split() for line in _build_abundance_controls(**kw)[3].splitlines())


def test_relative_elements_become_solar_plus_feh_plus_xfe():
    rows = {"a": "+0.40", "ca": "+0.20", "si": "-0.10", "fe": "+7.000"}
    block = _block(abundances=rows, feh=-1.0, relative=["ca", "si"])
    assert block["20"] == f"{6.32 - 1.0 + 0.20:+0.3f}"  # total [Ca/Fe]: [alpha/Fe] is not added
    assert block["14"] == f"{7.567 - 1.0 - 0.10:+0.3f}"
    assert block["26"] == "+7.000"  # not listed: absolute, as before


def test_unlisted_elements_stay_absolute():
    assert _block(abundances={"ca": "+6.000"}, feh=-1.0)["20"] == "+6.000"


def test_nlte_applied_abundance_is_not_converted_again():
    block = _block(abundances={"ca": "+5.520"}, feh=-1.0, relative=["ca"], already_absolute=["ca"])
    assert block["20"] == "+5.520"


def test_config_validates_and_flattens(tmp_path):
    cfg = TurbospectrumConfig(project_root=str(tmp_path), relative_abundances=["Ca", "mg", "o", "ca"])
    assert cfg.relative_abundances == ["ca", "mg"]  # o is always [X/Fe]
    for bad in (["fe"], ["xx"]):
        with pytest.raises(ValueError, match="relative"):
            TurbospectrumConfig(project_root=str(tmp_path), relative_abundances=bad)


def test_pipeline_key_reaches_the_synthesis_config(tmp_path):
    from scripts.run_turbospectrum import _normalize_config_dict
    flat = _normalize_config_dict({"paths": {}, "abundances": {"relative": ["ca", "si"]}}, default_project_root=str(tmp_path))
    assert flat["relative_abundances"] == ["ca", "si"]
