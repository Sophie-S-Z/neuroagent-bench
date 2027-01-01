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


def distance(a: float, b: float, period: float | None = None) -> float:
    """How far apart two answers are. Angles wrap around, so 355 and 5 degrees are 10 apart."""
    d = abs(a - b)
    return min(d % period, period - d % period) if period else d


def _make_case(task: Task, seed: list[int], trap: bool, path: Path) -> dict:
    """Write one session. Return its answer, its tolerance, and the number that the mistake gives.

    Both analyses run on the written file. A session is thrown away and drawn again if the careful analysis misses
    the answer, if the trap has no effect, or if the usual fix does no harm to a decoy. So every case in a set is
    solvable and tests something.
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
                blanket = float(task.blanket(nwb)) if task.blanket and not trap else None
        tolerance = task.tolerance * abs(answer) if task.relative else task.tolerance
        solved_off, naive_off = distance(solved, answer, task.period), distance(naive, answer, task.period)
        blanket_off = np.inf if blanket is None else distance(blanket, answer, task.period)
        tests = naive_off > 2 * tolerance if trap else naive_off <= tolerance and blanket_off > 2 * tolerance
        if solved_off <= tolerance and tests:
            return {
                "task": task.id,
                "variant": "trap" if trap else "clean" if blanket is None else "decoy",
                "answer": float(answer),
                "tolerance": tolerance,
                "period": task.period,
                "mistake": naive if trap else blanket,
            }
    raise RuntimeError(f"{task.id}: no valid session in 20 draws")


def make(out: Path, seed: int, tasks: list[Task] = TASKS, repeats: int = 1) -> Path:
    """Write `repeats` pairs of cases for each task to `out`/cases, and the answers to `out`/key.json.

    A pair is a trap case and its clean twin. Each task draws from its own seed, derived from the task id, so adding
    a task changes no other case. The cases are written in a shuffled order, and every file gets the same time stamp,
    so the order does not pair the twins.
    """
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    if repeats < 1:
        raise ValueError("repeats must be 1 or more")
    cases = []
    for task in tasks:
        for repeat in range(repeats):
            pair_seed = [seed, zlib.crc32(task.id.encode()), repeat]
            names = np.random.default_rng([*pair_seed, 999]).bytes(8).hex()  # names show neither task nor variant
            cases += [(names[:8], task, True, pair_seed), (names[8:], task, False, pair_seed)]
    key = {}
    for i in np.random.default_rng([seed, 998]).permutation(len(cases)):
        case, task, trap, pair_seed = cases[i]
        folder = out / "cases" / case
        folder.mkdir(parents=True)
        truth = _make_case(task, [*pair_seed, trap], trap, folder / "session.nwb")
        (folder / "question.md").write_text(PROMPT.format(question=task.question, unit=task.unit), encoding="utf-8")
        key[case] = {**truth, "pair": pair_seed[2]}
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
    """`right`, `trapped` (the number that the obvious analysis gives), `overcorrected` (the number that the usual
    fix gives on a decoy), `wrong`, or `missing`."""
    if value is None:
        return "missing"
    tolerance = case["tolerance"] + 1e-9
    if distance(value, case["answer"], case["period"]) <= tolerance:
        return "right"
    if case["mistake"] is not None and distance(value, case["mistake"], case["period"]) <= tolerance:
        return "trapped" if case["variant"] == "trap" else "overcorrected"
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
    if "variant" not in next(iter(key["cases"].values()), {"variant": None}):
        raise ValueError("this key comes from neuroagent-bench 0.2 or earlier. Make the set again with `nab make`")
    cases = []
    for case, truth in key["cases"].items():
        path = answers / case / "answer.json"
        value, note = parse_answer(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else (None, "")
        cases.append({"case": case, **truth, "value": value, "note": note, "verdict": verdict(value, truth)})
    return {"agent": agent, "set": key["seed_hash"], "version": key["version"], "cases": cases}


def score(run: dict) -> dict[str, float | None]:
    """Share of cases right in each variant, and of pairs with both cases right. None if a run has no such cases."""
    groups = {"trap": [], "clean": [], "decoy": []}
    pairs = {}
    for case in run["cases"]:
        right = case["verdict"] == "right"
        groups[case["variant"]].append(right)
        pairs.setdefault((case["task"], case["pair"]), []).append(right)
    groups["both"] = [all(p) for p in pairs.values() if len(p) == 2]
    return {name: float(np.mean(values)) if values else None for name, values in groups.items()}
