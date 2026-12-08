from pathlib import Path

from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.eda import run_eda
from winnow_ml.data.prepare import prepare


def test_eda_writes_tables_and_figures(tmp_path: Path) -> None:
    spec = get_dataset("mini")
    prepare(spec, tmp_path / "proc")
    table = run_eda(spec, tmp_path / "proc", tmp_path / "results")
    text = table.read_text(encoding="utf-8")
    assert "| train |" in text and "| test |" in text
    figs = {p.name for p in (tmp_path / "results" / "figures").glob("*.png")}
    for kind in ("history_length", "candidates", "categories", "popularity", "hourly"):
        assert f"eda_mini_{kind}.png" in figs
