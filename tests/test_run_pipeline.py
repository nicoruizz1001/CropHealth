import json

import pytest

import run_pipeline as rp

A = "from src.helper import VALUE\nfrom pathlib import Path\nPath('a.txt').write_text(Path('raw.txt').read_text() + VALUE)\nprint('ran a')\n"
B = "from pathlib import Path\nPath('b.txt').write_text('b' + Path('a.txt').read_text())\n"
STAGES = [rp.Stage("raw", "src.raw", "", (), ("raw.txt",), group="download"),
          rp.Stage("a", "src.a", "", ("raw",), ("a.txt",)),
          rp.Stage("b", "src.b", "", ("a",), ("b.txt",), group="benchmark")]


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / rp.LOGS).mkdir(parents=True)
    for name, text in {"src/__init__.py": "", "src/helper.py": "VALUE = '1'\n", "src/a.py": A, "src/b.py": B,
                       "raw.txt": "x"}.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    return tmp_path


def ran(caplog, settings=None, **options):
    caplog.clear()
    stages = {s.name: s for s in STAGES}
    with caplog.at_level("INFO"):
        rp.run(STAGES[1:], stages, settings or {"x": 1}, **options)
    return [r.args[0].split()[-1] for r in caplog.records if "done" in r.msg or "would run" in r.msg]


def test_stages_rerun_only_when_something_they_use_changes(project, caplog):
    assert ran(caplog) == ["a", "b"]
    assert ran(caplog) == []
    (project / "src/helper.py").write_text("VALUE = 'longer'\n")  # new length, or Python may reuse its bytecode
    assert ran(caplog, dry_run=True) == ["a", "b"]
    assert ran(caplog) == ["a", "b"]
    (project / "raw.txt").write_text("y")
    assert ran(caplog) == ["a", "b"]
    (project / "b.txt").write_text("edited")
    assert ran(caplog) == ["b"]
    assert ran(caplog, settings={"x": 2}) == ["a", "b"]
    assert ran(caplog, settings={"x": 2}, force=True) == ["a", "b"]


def test_failed_stage_stops_and_resumes(project, caplog):
    ran(caplog)
    (project / "src/a.py").write_text("raise ValueError('broken')\n")
    with pytest.raises(SystemExit, match="Stage 'a' failed"):
        ran(caplog)
    assert "broken" in (project / rp.LOGS / "a.log").read_text()
    assert "a" not in json.loads((project / rp.STATE).read_text())
    (project / "src/a.py").write_text(A)
    assert ran(caplog) == ["a"]  # its output is unchanged, so b stays valid


def test_benchmark_stage_cannot_change_real_results(project, caplog):
    (project / "src/b.py").write_text(B + "Path('a.txt').write_text('synthetic')\n")
    with pytest.raises(SystemExit, match="changed real results: a.txt"):
        ran(caplog)


def test_missing_input_names_the_command(project, caplog):
    (project / "raw.txt").unlink()
    with pytest.raises(SystemExit, match="--download"):
        ran(caplog)


def test_stage_selection():
    stages = {s.name: s for s in STAGES}
    assert [s.name for s in rp.choose(stages, [], None, False)] == ["a", "b"]
    assert [s.name for s in rp.choose(stages, [], None, True)] == ["raw", "a", "b"]
    assert [s.name for s in rp.choose(stages, [], "b", False)] == ["b"]
    with pytest.raises(SystemExit, match="Unknown"):
        rp.choose(stages, ["nope"], None, False)
    with pytest.raises(SystemExit, match="network"):
        rp.choose(stages, ["raw"], None, False)


def test_real_stage_order_and_settings():
    from src.field_selection import read_project
    settings = read_project()
    for stages in (rp.STAGES, rp.pilot_stages(settings)):
        seen = set()
        for stage in stages:
            assert set(stage.needs) <= seen and stage.module in rp.module_files(stage.module)
            seen.add(stage.name)
    rp.check_settings(settings)
    settings["anomaly_detection"]["anomaly_threshold"] = 0.1
    with pytest.raises(SystemExit, match="must be negative"):
        rp.check_settings(settings)
