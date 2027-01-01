import json
import os
import re
import subprocess
import sys
import warnings
import zlib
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
from neuroagentbench.bench import distance, make, parse_answer, score, verdict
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
        value = case["answer"] if case[field] is None else case[field]
        (folder / name / "answer.json").write_text(json.dumps({"value": value, "note": "a </script> b"}))


def test_every_task_has_a_trap_case_and_a_twin(bench):
    _, cases = bench
    twin = {t.id: "decoy" if t.blanket else "clean" for t in TASKS}
    expected = sorted((t.id, v) for t in TASKS for v in ("trap", twin[t.id]))
    assert sorted((c["task"], c["variant"]) for c in cases.values()) == expected


def test_mistakes_are_far_from_the_answer(bench):
    """`make` checks that the careful analysis finds the answer. The mistake must also be far from it."""
    for case in bench[1].values():
        task = TASK[case["task"]]
        assert case["tolerance"] == pytest.approx(task.tolerance * (abs(case["answer"]) if task.relative else 1))
        if case["variant"] == "clean":
            assert case["mistake"] is None
        else:
            assert distance(case["mistake"], case["answer"], case["period"]) > 2 * case["tolerance"]


def test_each_decoy_has_a_reason_and_a_fix():
    for task in TASKS:
        assert bool(task.decoy) == bool(task.blanket), task.id


def _best_guess(fit, test, task):
    """Pass rate on `test` of the one number that passes most cases of `fit`."""

    def hits(guess, answers):
        tolerance = task.tolerance * np.abs(answers) if task.relative else task.tolerance
        return np.array([distance(guess, a, task.period) for a in answers]) <= tolerance + 1e-9

    guesses = np.r_[fit, np.linspace(fit.min(), fit.max(), 300)]
    return hits(max(guesses, key=lambda g: hits(g, fit).sum()), test).mean()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_a_constant_guess_fails(task):
    """A number chosen without the file, fitted on 30 seeds, passes under 10% of cases from 30 other seeds."""
    for trap in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            answers = np.array(
                [task.build(np.random.default_rng([s, zlib.crc32(task.id.encode()), trap]), trap)[1] for s in range(60)]
            )
        assert _best_guess(answers[:30], answers[30:], task) < 0.1, trap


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
    paths = [*(out / "cases").rglob("*"), out / "cases"]
    assert len({p.stat().st_mtime for p in paths}) == 1
    dates = set()
    for name in cases:
        with h5py.File(out / "cases" / name / "session.nwb") as f:
            dates.add(f["file_create_date"][0])
    assert len(dates) == 1


def test_write_order_is_shuffled(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(bench_module, "_make_case", lambda task, seed, trap, path: order.append((task.id, trap)) or {})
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


def _strings(path: Path) -> list[str]:
    """Every name, text attribute and text dataset in an HDF5 file."""
    found = []

    def visit(name, obj):
        found.append(name)
        found.extend(str(v) for v in obj.attrs.values() if isinstance(v, str | bytes))
        if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "OSU":
            found.extend(str(v) for v in np.ravel(obj[()]))

    with h5py.File(path) as f:
        f.visititems(visit)
    return found


def test_variants_share_their_text(bench):
    """The trap file and its clean twin describe themselves in the same words, and no text states the trap."""
    out, cases = bench
    texts = {}
    for name, case in cases.items():
        texts.setdefault(case["task"], []).append(_texts(out / "cases" / name / "session.nwb"))
    for task, (a, b) in texts.items():
        # a decoy says in one description why the usual fix does not apply, and the trap says the opposite
        assert len(a ^ b) <= (2 if TASK[task].blanket else 0), (task, a ^ b)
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
        assert not re.search(r"\btrap|\bdecoy", " ".join(_strings(folder / "session.nwb")).lower())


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
    case = {"variant": "trap", "answer": 5.0, "mistake": 9.0, "tolerance": 1, "period": None}
    assert [verdict(v, case) for v in (5, 6, 7, 9, None)] == ["right", "right", "wrong", "trapped", "missing"]
    assert verdict(9, case | {"variant": "decoy"}) == "overcorrected"
    assert verdict(9, case | {"variant": "clean", "mistake": None}) == "wrong"
    assert verdict(7, case | {"tolerance": 2}) == "right"  # the key, not the current task list, sets the tolerance
    angle = case | {"answer": 355.0, "mistake": 300.0, "tolerance": 10, "period": 360}
    assert [verdict(v, angle) for v in (5, 345, 20, 295)] == ["right", "right", "wrong", "trapped"]


def test_score_of_a_partial_run():
    def case(task, variant, verdict, pair=0):
        return {"task": task, "variant": variant, "pair": pair, "verdict": verdict}

    run = {"cases": [case("a", "trap", "right"), case("b", "trap", "wrong")]}
    assert score(run) == {"trap": 0.5, "clean": None, "decoy": None, "both": None}
    run["cases"] += [case("a", "clean", "right"), case("a", "trap", "right", 1), case("a", "decoy", "wrong", 1)]
    assert score(run) == {"trap": 2 / 3, "clean": 1, "decoy": 0, "both": 0.5}


def test_repeats_make_independent_pairs(tmp_path):
    key = json.loads(make(tmp_path / "set", 1, [TASK["free-rewards"]], repeats=3).read_text())["cases"]
    pairs = sorted((c["pair"], c["variant"]) for c in key.values())
    assert pairs == [(p, v) for p in range(3) for v in ("decoy", "trap")]
    assert len({c["answer"] for c in key.values()}) == 6
    with pytest.raises(ValueError):
        make(tmp_path / "none", 1, repeats=0)


def test_make_grade_report(bench, tmp_path, capsys):
    out, cases = bench
    results, report = tmp_path / "results.json", tmp_path / "report.html"
    for agent, field in [("Careful", "answer"), ("Hasty", "mistake"), ("Hasty", "mistake")]:
        write_answers(tmp_path / agent, cases, field)
        main(["grade", str(out / "key.json"), str(tmp_path / agent), "--agent", agent, "-o", str(results)])
    runs = json.loads(results.read_text(encoding="utf-8"))
    assert [r["agent"] for r in runs] == ["Careful", "Hasty"]
    assert score(runs[0]) == {"trap": 1, "clean": 1, "decoy": 1, "both": 1}
    assert score(runs[1]) == {"trap": 0, "clean": 1, "decoy": 0, "both": 0}
    main(["report", str(results), "-o", str(report)])
    page = report.read_text(encoding="utf-8")
    assert "__" + "DATA__" not in page and "a </script>" not in page

    with pytest.raises(SystemExit):
        main(["make", str(out), "--seed", "1"])
    assert "is not empty" in capsys.readouterr().err

    old_key = tmp_path / "old-key.json"
    old_key.write_text(json.dumps({"seed": 1, "version": "0.2.0", "cases": {"a": {"trap": True}}}))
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


def _one_task(out, seed, repeats):
    return make(out, seed, [TASK["electrode-rows"]], repeats)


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
        "t.make = lambda out, seed, repeats: bench.make(out, seed, [bench.TASKS[0]])\n"
        "t.neuroagentbench(seed=1, sandbox_type='local')\n"
        "import tempfile, glob; assert glob.glob(tempfile.gettempdir() + '/neuroagentbench-*')\n"
    )
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"TMPDIR": str(tmp_path)}, check=True)
    assert not list(tmp_path.iterdir())


def test_baseline_report_is_rendered_from_its_results():
    docs = Path(__file__).parents[1] / "docs" / "baselines"
    page = (docs / "report.html").read_text(encoding="utf-8")
    note = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)[1])["note"]
    assert page == render(json.loads((docs / "results.json").read_text(encoding="utf-8")), note)
