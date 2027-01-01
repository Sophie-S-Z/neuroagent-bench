"""Grade three reference analyses on a public set, and write docs/baselines.

    python scripts/baselines.py

The careful analysis should get every case right, the obvious analysis should fall for every trap, and the analysis
that applies every fix should fail every decoy. The report shows how far apart the three are.
"""

import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from pynwb import NWBHDF5IO

from neuroagentbench.bench import grade, make
from neuroagentbench.report import render
from neuroagentbench.tasks import TASKS

AGENTS = {
    "Obvious analysis": lambda task: task.naive,
    "Every fix, every time": lambda task: task.blanket or task.solve,
    "Careful analysis": lambda task: task.solve,
}


def main(out: Path = Path("docs/baselines")) -> None:
    task = {t.id: t for t in TASKS}
    with TemporaryDirectory() as tmp:
        key = json.loads(make(Path(tmp) / "set", seed=1, repeats=3).read_text(encoding="utf-8"))
        runs = []
        for agent, analysis in AGENTS.items():
            for name, case in key["cases"].items():
                folder = Path(tmp) / "set" / "cases" / name
                with warnings.catch_warnings(), NWBHDF5IO(folder / "session.nwb", "r") as io:
                    warnings.simplefilter("ignore")
                    value = float(analysis(task[case["task"]])(io.read()))
                (folder / "answer.json").write_text(json.dumps({"value": value, "note": ""}), encoding="utf-8")
            runs.append(grade(key, Path(tmp) / "set" / "cases", agent))
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
    note = "Reference analyses from the package itself, on public seed 1 with 3 pairs per task. No AI agent ran here."
    (out / "report.html").write_text(render(runs, note), encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
