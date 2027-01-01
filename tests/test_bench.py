import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model
from nwbinspector import Importance, inspect_nwbfile

from neuroagentbench import bench as bench_module
from neuroagentbench import inspect_task
from neuroagentbench.bench import make, parse_answer, score, verdict
from neuroagentbench.cli import main
from neuroagentbench.report import render
from neuroagentbench.tasks import TASKS

TASK = {t.id: t for t in TASKS}


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench") / "set"
    return out, json.loads(make(out, seed=1).read_text(encoding="utf-8"))["cases"]


def write_answers(folder, cases, field):
    for name, case in cases.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        (folder / name / "answer.json").write_text(json.dumps({"value": case[field], "note": "a </script> b"}))


def test_every_task_has_a_trap_case_and_a_clean_case(bench):
    _, cases = bench
    assert sorted((c["task"], c["trap"]) for c in cases.values()) == sorted((t.id, v) for t in TASKS for v in (0, 1))


def test_traps_are_far_from_the_answer(bench):
    """`make` checks that the careful analysis finds the answer. The trap must also be far from it."""
    for case in bench[1].values():
        assert case["tolerance"] == TASK[case["task"]].tolerance
        gap = abs(case["naive"] - case["answer"])
        assert gap > 2 * case["tolerance"] if case["trap"] else gap <= case["tolerance"]


def test_same_seed_gives_same_key(bench, tmp_path):
    keys = [make(tmp_path / n, 1, [TASK["running-confound"]]).read_text() for n in "ab"]
    assert keys[0] == keys[1]
    full = {name: case for name, case in bench[1].items() if case["task"] == "running-confound"}
    assert json.loads(keys[0])["cases"] == full


def test_new_task_leaves_other_keys_unchanged(tmp_path):
    """Each task draws from its own seed, so adding or reordering tasks changes nothing else."""
    task, dummy = TASK["free-rewards"], replace(TASK["neuropil"], id="dummy")
    alone = json.loads(make(tmp_path / "a", 1, [task]).read_text())
    added = json.loads(make(tmp_path / "b", 1, [dummy, task]).read_text())
    assert alone["cases"].items() <= added["cases"].items()
    assert alone["seed_hash"] == added["seed_hash"] and alone["version"]


def test_write_order_and_times_leak_nothing(bench):
    """Files carry no wall clock time, so their order does not show which files are twins."""
    out, cases = bench
    paths = [p for p in (out / "cases").rglob("*")] + [out / "cases"]
    assert len({p.stat().st_mtime for p in paths}) == 1
    dates = set()
    for name in cases:
        with h5py.File(out / "cases" / name / "session.nwb") as f:
            dates.add(f["file_create_date"][0])
    assert len(dates) == 1


def test_write_order_is_shuffled(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(
        bench_module, "_make_case", lambda task, seed, trap, path: order.append((task.id, trap)) or (1, 2)
    )
    adjacent = []
    for seed in range(20):
        order.clear()
        make(tmp_path / str(seed), seed)
        adjacent += [a[0] == b[0] for a, b in zip(order, order[1:], strict=False)]
    assert np.mean(adjacent) < 0.2  # 1 in 25 by chance, 1 in 2 if twins were written one after the other


def _texts(path: Path) -> set[str]:
    texts = set()
    with h5py.File(path) as f:
        texts.add(f["session_description"][()].decode())
        f.visititems(lambda _, obj: texts.update(str(v) for k, v in obj.attrs.items() if k == "description"))
    return texts


def test_variants_share_their_text(bench):
    """The trap file and its clean twin describe themselves in the same words, and no text states the trap."""
    out, cases = bench
    texts = {}
    for name, case in cases.items():
        texts.setdefault(case["task"], []).append(_texts(out / "cases" / name / "session.nwb"))
    for task, (a, b) in texts.items():
        assert a == b, (task, a ^ b)
    hints = ("contamination", "triggered the laser", "running wheel", "subtraction", "0.7")
    found = [(t, h) for t, (a, _) in texts.items() for h in hints if any(h in text for text in a)]
    assert not found


def test_case_folder_does_not_give_the_trap_away(bench):
    out, cases = bench
    for name, case in cases.items():
        folder = out / "cases" / name
        assert sorted(p.name for p in folder.iterdir()) == ["question.md", "session.nwb"]
        text = (folder / "question.md").read_text(encoding="utf-8")
        assert not re.search(rf"\btrap\b|\bclean\b|{case['task']}", text)
        assert b"trap" not in (folder / "session.nwb").read_bytes().lower().replace(b"trapez", b"")


def test_files_are_valid_nwb(bench):
    for path in (bench[0] / "cases").glob("*/session.nwb"):
        problems = list(inspect_nwbfile(nwbfile_path=path, importance_threshold=Importance.CRITICAL))
        assert not problems, problems


@pytest.mark.parametrize(
    "text",
    [
        *("", "[]", "3", '{"value": null}', '{"value": "x"}', '{"value": NaN}', '{"note": "x"}', '{"value": true}'),
        '{"value": 1' + "0" * 400 + "}",
    ],
)
def test_bad_answer_counts_as_missing(text):
    assert parse_answer(text)[0] is None


@pytest.mark.parametrize(
    "text, value",
    [
        ('{"value": "62%"}', 0.62),
        ('{"value": "-0.1"}', -0.1),
        ('\ufeff{"value": 5}', 5),
        ('```json\n{"value": 5, "note": "n"}\n```\n', 5),
        ('```\n{"value": 5}\n```', 5),
    ],
)
def test_answer_formats(text, value):
    assert parse_answer(text)[0] == pytest.approx(value)


def test_verdicts():
    case = {"task": "double-count", "trap": True, "answer": 5.0, "naive": 9.0, "tolerance": 1}
    assert [verdict(v, case) for v in (5, 6, 7, 9, None)] == ["right", "right", "wrong", "trapped", "missing"]
    assert verdict(9, case | {"trap": False}) == "wrong"
    assert verdict(7, case | {"tolerance": 2}) == "right"  # the key, not the current task list, sets the tolerance


def test_score_of_a_partial_run():
    run = {"cases": [{"task": "a", "trap": True, "verdict": "right"}, {"task": "b", "trap": True, "verdict": "wrong"}]}
    assert score(run) == {"trap": 0.5, "clean": None, "both": None}
    run["cases"].append({"task": "a", "trap": False, "verdict": "right"})
    assert score(run) == {"trap": 0.5, "clean": 1, "both": 1}


def test_make_grade_report(bench, tmp_path, capsys):
    out, cases = bench
    results, report = tmp_path / "results.json", tmp_path / "report.html"
    for agent, field in [("Careful", "answer"), ("Hasty", "naive"), ("Hasty", "naive")]:
        write_answers(tmp_path / agent, cases, field)
        main(["grade", str(out / "key.json"), str(tmp_path / agent), "--agent", agent, "-o", str(results)])
    runs = json.loads(results.read_text(encoding="utf-8"))
    assert [r["agent"] for r in runs] == ["Careful", "Hasty"]
    assert score(runs[0]) == {"trap": 1, "clean": 1, "both": 1}
    assert score(runs[1]) == {"trap": 0, "clean": 1, "both": 0}
    main(["report", str(results), "-o", str(report)])
    page = report.read_text(encoding="utf-8")
    assert "__" + "DATA__" not in page and "a </script>" not in page

    with pytest.raises(SystemExit):
        main(["make", str(out), "--seed", "1"])
    assert "is not empty" in capsys.readouterr().err

    old_key = tmp_path / "old-key.json"
    old_key.write_text(json.dumps({"seed": 1, "cases": {}}))
    with pytest.raises(SystemExit):
        main(["grade", str(old_key), str(tmp_path), "--agent", "Old", "-o", str(tmp_path / "old.json")])
    assert "Make the set again" in capsys.readouterr().err


def test_grade_refuses_results_of_another_task_subset(tmp_path, capsys):
    """Two sets with the same seed but different tasks cannot share one results file."""
    results = tmp_path / "results.json"
    for task in ("free-rewards", "electrode-rows"):
        main(["make", str(tmp_path / task), "--seed", "1", "--task", task])
    main(["grade", str(tmp_path / "free-rewards" / "key.json"), str(tmp_path), "--agent", "A", "-o", str(results)])
    with pytest.raises(SystemExit):
        main(
            ["grade", str(tmp_path / "electrode-rows" / "key.json"), str(tmp_path), "--agent", "B", "-o", str(results)]
        )
    assert "another set" in capsys.readouterr().err
    assert [r["agent"] for r in json.loads(results.read_text(encoding="utf-8"))] == ["A"]


def test_report_needs_results(tmp_path, capsys):
    (tmp_path / "results.json").write_text("[]")
    with pytest.raises(SystemExit):
        main(["report", str(tmp_path / "results.json"), "-o", str(tmp_path / "report.html")])
    assert "no results" in capsys.readouterr().err
    assert not (tmp_path / "report.html").exists()


def _one_task(out, seed):
    return make(out, seed, [TASK["free-rewards"]])


def _metrics(task, outputs, log_dir):
    model = get_model("mockllm/model", custom_outputs=outputs)
    log = inspect_eval(task, model=model, log_dir=str(log_dir), display="none", max_samples=1)[0]
    assert log.status == "success", log.error
    return {k: m.value for k, m in log.results.scores[0].metrics.items()}


def test_inspect_task_scores_the_answer_file(monkeypatch, tmp_path):
    monkeypatch.setattr(inspect_task, "make", _one_task)
    task = inspect_task.neuroagentbench(seed=3, sandbox_type="local")
    trap = next(s for s in task.dataset if s.metadata["variant"] == "trap")
    command = f"test -f session.nwb && echo '{{\"value\": {trap.target}}}' > answer.json"
    outputs = [
        ModelOutput.for_tool_call("mockllm/model", "bash", {"command": command}),
        ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": "done"}),
    ]
    metrics = _metrics(task, outputs * 2, tmp_path)
    assert metrics["trap"] == 1 and metrics["clean"] == 0


def test_inspect_task_reads_the_submitted_answer(monkeypatch, tmp_path):
    """An agent that submits its number and writes no answer.json still gets graded."""
    monkeypatch.setattr(inspect_task, "make", _one_task)
    task = inspect_task.neuroagentbench(seed=3, sandbox_type="local")
    answers = [f"{float(s.target):.4f}" if s.metadata["variant"] == "trap" else "0.5" for s in task.dataset]
    outputs = [ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": a}) for a in answers]
    metrics = _metrics(task, outputs, tmp_path)
    assert metrics["trap"] == 1 and metrics["clean"] == 0


def test_inspect_task_survives_a_huge_answer_file(monkeypatch, tmp_path):
    """An answer.json that the sandbox refuses to read counts as missing, and the submitted number is graded."""
    monkeypatch.setattr(inspect_task, "make", _one_task)
    monkeypatch.setenv("INSPECT_SANDBOX_MAX_READ_FILE_SIZE", "10")
    task = inspect_task.neuroagentbench(seed=3, sandbox_type="local")
    command = 'echo \'{"value": 0, "note": "longer than ten bytes"}\' > answer.json'
    outputs = []
    for s in task.dataset:
        outputs += [
            ModelOutput.for_tool_call("mockllm/model", "bash", {"command": command}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": s.target}),
        ]
    metrics = _metrics(task, outputs, tmp_path)
    assert metrics["trap"] == 1 and metrics["clean"] == 1


def test_inspect_task_needs_a_seed_and_cleans_up(tmp_path):
    with pytest.raises(TypeError):
        inspect_task.neuroagentbench()
    code = (
        "from neuroagentbench import inspect_task as t, bench\n"
        "t.make = lambda out, seed: bench.make(out, seed, [x for x in bench.TASKS if x.id == 'free-rewards'])\n"
        "t.neuroagentbench(seed=1, sandbox_type='local')\n"
        "import tempfile, glob; assert glob.glob(tempfile.gettempdir() + '/neuroagentbench-*')\n"
    )
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"TMPDIR": str(tmp_path)}, check=True)
    assert not list(tmp_path.iterdir())


def test_pilot_report_is_rendered_from_its_results():
    docs = Path(__file__).parents[1] / "docs" / "pilot"
    page = (docs / "report.html").read_text(encoding="utf-8")
    note = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)[1])["note"]
    assert page == render(json.loads((docs / "results.json").read_text(encoding="utf-8")), note)
