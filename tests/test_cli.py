import json

from pose_annotation.cli import main


def test_compare_cli_writes_outputs(tmp_path, capsys):
    rc = main(["compare", "--output-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1432488.9476" in out
    assert "46209.3209" in out
    assert "98.85%" in out
    payload = json.loads((tmp_path / "annotation_metrics.json").read_text())
    assert payload["rows"] == 15790
    assert (tmp_path / "per_joint_metrics.csv").exists()
    assert (tmp_path / "figures" / "median_error_by_joint.png").exists()
