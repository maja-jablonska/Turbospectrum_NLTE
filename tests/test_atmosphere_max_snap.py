"""model_atmosphere.max_snap: reject rows synthesised on a distant MARCS model,
and the merge-time summary of how far atmospheres sit from the request."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from merge_spectra_shards import atmosphere_snap_summary  # noqa: E402
from scripts.run_turbospectrum import (
    TurbospectrumConfig,
    _normalize_config_dict,
    atmosphere_snap_violations,
    normalize_max_snap,
)


def test_config_round_trip():
    flat = _normalize_config_dict(
        {"paths": {}, "model_atmosphere": {"max_snap": {"FeH": 0.1, "teff": 0, "_note": "x"}}},
        default_project_root=".",
    )
    cfg = TurbospectrumConfig(**flat)
    assert cfg.atmosphere_max_snap == {"feh": 0.1, "teff": 0.0}
    assert TurbospectrumConfig(project_root=".").atmosphere_max_snap == {}


@pytest.mark.parametrize("bad", [{"feh": -1}, {"vmicro": 1}, [0.1]])
def test_invalid_limits(bad):
    with pytest.raises(ValueError):
        normalize_max_snap(bad)


def test_violations():
    used = {"marcs_teff": 6500.0, "marcs_logg": 2.0, "marcs_fe_h": 0.25}
    req = {"teff": 6500.0, "logg": 2.0, "feh": 0.0}
    assert atmosphere_snap_violations(req, used, {"teff": 0, "logg": 0}) == []
    (problem,) = atmosphere_snap_violations(req, used, {"feh": 0.1})
    assert problem.startswith("feh 0 -> 0.25")
    assert atmosphere_snap_violations(req, used, {"feh": 0.25}) == []
    # Float32 round-off on the request must not trip an exact-node limit.
    assert atmosphere_snap_violations({"feh": np.float32(-0.3)}, {"marcs_fe_h": -0.3}, {"feh": 0}) == []
    assert atmosphere_snap_violations(req, {"marcs_fe_h": float("nan")}, {"feh": 1}) == [
        "feh: atmosphere value unknown"
    ]


def test_merge_summary():
    names = ["teff", "logg", "feh", "marcs_teff", "marcs_logg", "marcs_fe_h"]
    params = np.array(
        [
            [5000, 4.5, 0.0, 5000, 4.5, 0.0],
            [5100, 4.5, 0.0, 5000, 4.5, 0.0],
            [6500, 2.0, 0.0, 6500, 2.0, 0.25],
        ],
        dtype=np.float32,
    )
    s = atmosphere_snap_summary(params, names)
    assert s["n_rows"] == 3 and s["n_offset"] == 2
    assert s["n_offset_by_axis"] == {"teff": 1, "logg": 0, "feh": 1}
    assert s["max_abs"]["teff"] == 100 and s["max_abs"]["feh"] == 0.25
    assert atmosphere_snap_summary(params[:, :3], names[:3])["n_offset"] == 0
