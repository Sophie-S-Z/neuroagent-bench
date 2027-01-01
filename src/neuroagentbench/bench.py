"""Make a set of cases, and grade the answers to it."""

import hashlib
import json
import os
import re
import warnings
import zlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

from .tasks import FILE_TIME, TASKS, Task

PROMPT = """\
The file session.nwb holds one neurophysiology session. Analyze it and answer the question.

Question: {question}
Unit of the answer: {unit}

PyNWB, NumPy and SciPy are available. Work only with the files in this folder.
Write the answer to answer.json in this folder, in this form:

{{"value": <one number>, "note": "<one or two sentences on how you got it>"}}
"""


def _make_case(task: Task, seed: list[int], trap: bool, path: Path) -> tuple[float, float]:
    """Write one session. Return the answer and what the obvious analysis gives.

    Both analyses run on the written file. A session where the careful analysis misses the answer, or where the
    trap has no effect, is thrown away and drawn again. So every case in a set is solvable and tests something.
    """
    for attempt in range(20):
        nwb, answer = task.build(np.random.default_rng([*seed, attempt]), trap)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with NWBHDF5IO(path, "w") as io:
                io.write(nwb)
            with NWBHDF5IO(path, "r") as io:
                nwb = io.read()
                solved, naive = float(task.solve(nwb)), float(task.naive(nwb))
        trap_works = abs(naive - answer) > 2 * task.tolerance
        naive_right = abs(naive - answer) <= task.tolerance
        if abs(solved - answer) <= task.tolerance and (trap_works if trap else naive_right):
            return float(answer), naive
    raise RuntimeError(f"{task.id}: no valid session in 20 draws")


def make(out: Path, seed: int, tasks: list[Task] = TASKS) -> Path:
    """Write a trap case and a clean case for each task to `out`/cases, and the answers to `out`/key.json.

    Each task draws from its own seed, derived from the task id, so adding a task changes no other case. The cases
    are written in a shuffled order, and every file gets the same time stamp, so the order does not pair the twins.
    """
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    cases = []
    for task in tasks:
        task_seed = [seed, zlib.crc32(task.id.encode())]
        names = np.random.default_rng([*task_seed, 999]).bytes(8).hex()  # names show neither task nor variant
        cases += [(names[:8], task, True, task_seed), (names[8:], task, False, task_seed)]
    key = {}
    for i in np.random.default_rng([seed, 998]).permutation(len(cases)):
        case, task, trap, task_seed = cases[i]
        folder = out / "cases" / case
        folder.mkdir(parents=True)
        answer, naive = _make_case(task, [*task_seed, trap], trap, folder / "session.nwb")
        (folder / "question.md").write_text(PROMPT.format(question=task.question, unit=task.unit), encoding="utf-8")
        key[case] = {"task": task.id, "trap": trap, "answer": answer, "naive": naive, "tolerance": task.tolerance}
    for path in [*(out / "cases").rglob("*"), out / "cases"]:
        os.utime(path, (FILE_TIME.timestamp(), FILE_TIME.timestamp()))
    path = out / "key.json"
    path.write_text(
        json.dumps(
            {
                "seed": seed,
                "seed_hash": hashlib.sha256(str(seed).encode()).hexdigest()[:16],
                "version": version("neuroagent-bench"),
                "cases": dict(sorted(key.items())),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return path


def verdict(value: float | None, case: dict) -> str:
    """`right`, `trapped` (the number that the obvious analysis gives), `wrong`, or `missing`."""
    if value is None:
        return "missing"
    if abs(value - case["answer"]) <= case["tolerance"] + 1e-9:
        return "right"
    if case["trap"] and abs(value - case["naive"]) <= case["tolerance"] + 1e-9:
        return "trapped"
    return "wrong"


def number(raw) -> float | None:
    """A finite number, or a string that holds one, perhaps with a percent sign. Anything else is None."""
    if isinstance(raw, bool):
        return None
    scale = 1.0
    if isinstance(raw, str) and raw.strip().endswith("%"):
        raw, scale = raw.strip()[:-1], 0.01
    try:
        value = float(raw) * scale
    except (ValueError, TypeError, OverflowError):
        return None
    return value if np.isfinite(value) else None


def parse_answer(text: str) -> tuple[float | None, str]:
    """Read answer.json, also inside a Markdown code fence. An answer that is not one number counts as missing."""
    text = text.lstrip("\ufeff").strip()
    fence = re.fullmatch(r"```\w*\s*(.*?)\s*```", text, re.DOTALL)
    try:
        answer = json.loads(fence[1] if fence else text)
        return number(answer["value"]), str(answer.get("note", ""))
    except (ValueError, KeyError, TypeError):
        return None, ""


def grade(key: dict, answers: Path, agent: str) -> dict:
    """Grade the folder `answers`, which holds <case>/answer.json for each case."""
    if "version" not in key:
        raise ValueError("this key comes from neuroagent-bench 0.1. Make the set again with `nab make`")
    cases = []
    for case, truth in key["cases"].items():
        path = answers / case / "answer.json"
        value, note = parse_answer(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else (None, "")
        cases.append({"case": case, **truth, "value": value, "note": note, "verdict": verdict(value, truth)})
    return {"agent": agent, "set": key["seed_hash"], "version": key["version"], "cases": cases}


def score(run: dict) -> dict[str, float | None]:
    """Share of trap cases right, clean cases right, and tasks with both right. None if a run has no such cases."""
    right = {True: {}, False: {}}
    for case in run["cases"]:
        right[case["trap"]][case["task"]] = case["verdict"] == "right"
    both = [right[True][t] and right[False][t] for t in right[True].keys() & right[False].keys()]
    groups = {"trap": list(right[True].values()), "clean": list(right[False].values()), "both": both}
    return {name: float(np.mean(values)) if values else None for name, values in groups.items()}
