# neuroagent-bench

Find out if an AI agent notices the mistakes that ruin a neurophysiology analysis, before you trust it with your data.

An agent can run clean code, report a plausible number and still be wrong. The two clocks drifted apart. The spike sorter found one neuron twice. The light pulse made an artifact that looks like a spike. neuroagent-bench gives an agent NWB files with problems like these and one plain question per file. Then it shows which problems the agent missed.

![Results of three Claude models. Each dot is an answer. It falls on the right number, or on the number that the mistake gives.](docs/report.png)

## How it works

- **The answer is known.** Every session is simulated, so no expert has to grade the result. Each file is checked when it is made: a careful analysis of that file must find the answer, and the obvious analysis must miss it.
- **A wrong answer tells you why.** The benchmark knows which number each mistake gives. An answer of 11 neurons where 5 is right means that the agent counted the light artifacts.
- **Each task has a clean twin.** The twin has the same structure and the same descriptions, without the problem. It catches an agent that reports a problem that is not there. It does not yet catch an agent that applies every fix on principle: the careful analysis gets the twin right too.
- **You can keep the test private.** A new seed makes new files with new answers. Each task draws from its own seed, so adding a task changes no other case.

## The tasks

| Task | What goes wrong |
| --- | --- |
| Two clocks | Stimulus and spike times come from clocks that drift apart |
| Gain per channel | The stored voltage needs a second, per-channel factor |
| Gaps in the recording | The unit was observed for only part of the session |
| One neuron, two units | The sorter found four neurons twice |
| Laser that follows running | Running triggers the laser and also raises the firing rate |
| Blocks and slow drift | A decoder learns the block in place of the stimulus |
| Neuropil in the signal | Light from the surround hides a suppressed cell |
| Row numbers and ids | Electrode references are rows, and the ids are in another order |
| Trials the rig solved | Free rewards count as correct choices |
| Light artifact | Voltage steps from the laser look like spikes |
| The monitor is late (hard) | The grating appears after the logged time, and only the photodiode shows it |
| Spikes lost below threshold (hard) | The neuron moves away, and the detector loses 40% of its spikes |
| Three problems at once (hard) | Two clocks, light artifacts and double units in one file |

The report links each task to a paper or manual that describes the problem.

## Install

Python 3.10 or later. The core needs only PyNWB and NumPy.

```bash
git clone https://github.com/Sophie-S-Z/neuroagent-bench
pip install -e neuroagent-bench
```

## Test any agent

```bash
nab make my-set --seed 48151623
```

This writes 26 folders to `my-set/cases` in about 10 seconds (40 MB). Each holds `session.nwb` and `question.md`. The cases are written in a random order, and all files carry the same time stamp. The answers, the tolerances and the package version are in `my-set/key.json`.

1. Copy `my-set/cases` to a place where the agent can work. Keep `key.json` and the seed away from it.
2. Start a new session for each folder, and give the agent only that folder. Ask it to follow `question.md`. It writes `answer.json` in that folder.
3. Grade the answers and make the report.

```bash
nab grade my-set/key.json path/to/cases --agent "My agent" -o results.json
nab report results.json -o report.html
```

Grade more agents into the same `results.json` to compare them side by side. The report is one HTML file that works offline.

## Test a model with Inspect

The benchmark is also an [Inspect](https://inspect.aisi.org.uk) task. Each case runs in its own Docker container without a network.

```bash
pip install -e "neuroagent-bench[inspect]"
inspect eval neuroagentbench/neuroagentbench --model anthropic/claude-opus-5-6 -T seed=48151623
```

The seed is required. Inspect reports the accuracy for trap cases and for clean cases. If the agent submits its number and writes no `answer.json`, the submitted number is graded.

## Pilot results

| Agent | Traps avoided (95% CI) | Clean files right |
| --- | --- | --- |
| Claude Haiku 5.5 | 8 of 13 (36 to 82%) | 13 of 13 |
| Claude Sonnet 5.6 | 12 of 13 (67 to 99%) | 13 of 13 |
| Claude Opus 5.6 | 13 of 13 (77 to 100%) | 13 of 13 |

Haiku counted artifacts and double units as neurons. It also reported a decoder accuracy of 0.98 for a population that carries no signal. For the lost spikes, its note named the problem, but its answer did not correct for it. Sonnet solved two of the three problems in the last task and missed the third.

Read these numbers with care:

- Each model answered each file once. The 95% intervals overlap, so these runs do not rank the models.
- Each agent answered 3 or 10 unrelated files in one session, and never both files of the same task. A suspicious file can put the agent on guard for the next one.
- The agents ran as Claude Code subagents without a sandbox. We told them to stay in their folder, but we could not check their transcripts.
- We wrote the hard tasks after the first round, because Sonnet and Opus solved all ten core tasks.
- The pilot used version 0.1. Its running and neuropil files described their own trap, and its file dates showed which files were twins.

The answers and notes are in [docs/pilot/results.json](docs/pilot/results.json).

## Limits

- A constant guess, made without the file, still passes some tasks, because their answers vary little across seeds. Version 0.3 widens the ranges.
- The clean twins do not yet punish blanket correction. Version 0.3 adds decoy twins where the usual fix is wrong.
- Opus solved every task in the pilot. The benchmark separates weak agents from strong ones, but it does not yet measure how far the strongest can go.
- Simulated sessions are cleaner than real ones. A good score here does not prove that an agent can handle your data.
- Agents get a precise question. In a real project, the choice of the question is part of the work.

[Neurodata Without Boredom](https://arxiv.org/abs/2605.12808) (Zhang and Branson, 2026) tests agents on eight real mouse datasets, with two human evaluators and manual reference solutions. Use it to see how agents handle real files. Use neuroagent-bench for a fast, repeatable check that needs no evaluator. [HEP-Ex-Bench](https://arxiv.org/abs/2611.28194) uses simulated data with known answers in particle physics.

## Add a task

A task is one entry in `src/neuroagentbench/tasks.py` with three functions: `build` simulates the session and returns the answer, `naive` makes the mistake, and `solve` avoids it. `nab make` runs both analyses on the written file and draws a new session if either gives an unexpected result.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && vulture && pytest
```

## License

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, change and share it for research, teaching and other noncommercial purposes. Commercial use needs written permission from the author. The report embeds Instrument Sans, which keeps its SIL Open Font License.
