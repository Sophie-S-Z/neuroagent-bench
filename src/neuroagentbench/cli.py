"""The `nab` command."""

import argparse
import json
from pathlib import Path

from .bench import grade, make, score
from .report import render
from .tasks import TASKS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("make", help="write a set of cases and its answer key")
    p.add_argument("out", type=Path, help="new folder for the set")
    p.add_argument("--seed", type=int, required=True, help="keep it private to keep the answers private")
    p.add_argument("--task", action="append", choices=[t.id for t in TASKS], help="only this task (repeatable)")
    p.add_argument("--repeats", type=int, default=1, help="pairs of cases per task, 5 or more to compare agents")

    p = commands.add_parser("grade", help="grade the answers of one agent")
    p.add_argument("key", type=Path, help="key.json from `nab make`")
    p.add_argument("answers", type=Path, help="folder that holds <case>/answer.json")
    p.add_argument("--agent", required=True, help="name to show in the report")
    p.add_argument("-o", "--out", type=Path, default=Path("results.json"), help="results file to add to")

    p = commands.add_parser("report", help="write the results as one HTML page")
    p.add_argument("results", type=Path)
    p.add_argument("-o", "--out", type=Path, default=Path("report.html"))
    p.add_argument("--note", default="", help="how the runs were made, shown on the page")

    args = parser.parse_args(argv)
    try:
        {"make": _make, "grade": _grade, "report": _report}[args.command](args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"nab: {error}\n")


def _make(args) -> None:
    tasks = [t for t in TASKS if not args.task or t.id in args.task]
    key = make(args.out, args.seed, tasks, args.repeats)
    print(f"Wrote {2 * len(tasks) * args.repeats} cases to {args.out / 'cases'}")
    print(f"Wrote the answers to {key}. Do not give this file to the agent.")


def _grade(args) -> None:
    run = grade(json.loads(args.key.read_text(encoding="utf-8")), args.answers, args.agent)
    runs = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else []
    cases = {c["case"] for c in run["cases"]}
    if any(r.get("set") != run["set"] or {c["case"] for c in r["cases"]} != cases for r in runs):
        raise ValueError(f"{args.out} holds results for another set of cases")
    runs = [r for r in runs if r["agent"] != args.agent] + [run]
    args.out.write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for case in run["cases"]:
        if case["verdict"] != "right":
            task, variant = case["task"], case["variant"]
            print(f"{case['verdict']:13} {task:17} {variant:6} {case['value']} (answer {case['answer']:.4g})")
    s = {name: "none" if v is None else f"{v:.0%}" for name, v in score(run).items()}
    print(f"{args.agent}: trap cases {s['trap']}, clean {s['clean']}, decoys {s['decoy']}, both in a pair {s['both']}")


def _report(args) -> None:
    args.out.write_text(render(json.loads(args.results.read_text(encoding="utf-8")), args.note), encoding="utf-8")
    print(f"Wrote {args.out}")
