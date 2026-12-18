from datetime import date

import pandas as pd

from src.common import ROOT, load_config
from src.dashboard import traj_payload


def test_traj_payload_offsets_and_values():
    df = pd.DataFrame({
        "serial_number": ["a", "a", "a", "b"],
        "date": [date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 5), date(2026, 3, 9)],
        "y": [0, 1, 1, 0], "smart_5_raw": [0, 2, 3, 7], "smart_187_raw": [1, 1, 1, 9],
    })
    out = traj_payload(df, [5, 187])
    assert out["a"]["d0"] == "2026-03-01" and out["a"]["d"] == [0, 1, 4]   # gaps kept via day offsets
    assert out["a"]["y"] == [0, 1, 1] and out["a"]["a"]["5"] == [0, 2, 3]
    assert out["b"]["d"] == [0] and out["b"]["a"]["187"] == [9]


def test_template_has_placeholders_and_no_network_use():
    cfg = load_config()
    html = (ROOT / cfg["dashboard"]["template"]).read_text(encoding="utf-8")
    assert "__DASHBOARD_DATA__" in html and "__DASHBOARD_TITLE__" in html
    for bad in ("http://", "https://", "fetch(", "XMLHttpRequest", "<script src"):
        assert bad not in html, bad
