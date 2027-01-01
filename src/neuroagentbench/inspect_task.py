"""The benchmark as an Inspect task: `inspect eval neuroagentbench/neuroagentbench --model ...`."""

import atexit
import json
import shutil
from pathlib import Path
from tempfile import mkdtemp

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, accuracy, grouped, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.tool import bash, python
from inspect_ai.util import OutputLimitExceededError, sandbox

from .bench import make, number, parse_answer, verdict


@scorer(metrics=[grouped(accuracy(), "variant"), stderr()])
def answer_file():
    """Read answer.json from the sandbox, or else the submitted answer, and compare its number with the known answer."""

    async def score(state: TaskState, target: Target) -> Score:
        try:
            value, note = parse_answer(await sandbox().read_file("answer.json"))
        except (OSError, UnicodeDecodeError, OutputLimitExceededError):
            value, note = None, ""
        if value is None:
            value, note = parse_answer(state.output.completion)
        if value is None:
            value = number(state.output.completion)
        result = verdict(value, state.metadata["case"])
        return Score(value=float(result == "right"), answer=str(value), explanation=f"{result}. {note}")

    return score


@task
def neuroagentbench(seed: int, repeats: int = 1, sandbox_type: str = "docker") -> Task:
    """All cases for one seed. Use your own seed, and keep it private, to rule out leaked answers."""
    out = Path(mkdtemp(prefix="neuroagentbench-"))
    atexit.register(shutil.rmtree, out, ignore_errors=True)  # the samples read their files from here until the end
    key = json.loads(make(out, seed, repeats=repeats).read_text(encoding="utf-8"))
    samples = [
        Sample(
            id=name,
            input=(out / "cases" / name / "question.md").read_text(encoding="utf-8"),
            target=str(case["answer"]),
            files={"session.nwb": str(out / "cases" / name / "session.nwb")},
            metadata={"case": case, "variant": case["variant"], "task": case["task"]},
        )
        for name, case in key["cases"].items()
    ]
    compose = str(Path(__file__).with_name("sandbox.compose.yaml"))
    return Task(
        dataset=samples,
        solver=react(tools=[bash(timeout=600), python(timeout=600)], submit=AgentSubmit(answer_only=True)),
        scorer=answer_file(),
        sandbox=("docker", compose) if sandbox_type == "docker" else sandbox_type,
        message_limit=100,
    )
