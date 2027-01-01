# neuroagent-bench

Find out if an AI agent notices the mistakes that ruin a neurophysiology analysis, before you trust it with your data.

An agent can run clean code, report a plausible number and still be wrong. The two clocks drifted apart. The spike sorter found one neuron twice. The light pulse made an artifact that looks like a spike. neuroagent-bench gives an agent NWB files with problems like these and one plain question per file. Then it shows which problems the agent missed.

![The report for three reference analyses. Each mark is a case. It falls on the right number, or on the number that the mistake gives.](docs/report.png)

## How it works

- **The answer is known.** Every session is simulated, so no expert has to grade the result. Each file is checked when it is made: a careful analysis of that file must find the answer, and the obvious analysis must miss it.
- **A wrong answer tells you why.** The benchmark knows which number each mistake gives. An answer of 11 neurons where 5 is right means that the agent counted the light artifacts.
- **Each trap has a twin.** The twin has the same structure without the problem. It catches an agent that reports a problem that is not there.
- **Some twins are decoys.** A decoy looks like the trap, but the usual fix gives a wrong number there. The stimulus times were already converted, or the free water came after a wrong choice. An agent that applies every fix by habit fails the decoys.
- **A guess does not pass.** The answers vary widely from seed to seed. A number that is chosen without the file passes under 10% of the cases of each task, and the test suite checks this for every task.
- **You can keep the test private.** A new seed makes new files with new answers. Each pair of cases draws from its own seed, so adding a task changes no other case.

## The tasks

| Task | What goes wrong | Twin |
| --- | --- | --- |
| Two clocks | Stimulus and spike times come from clocks that drift apart | Decoy |
| Gain per channel | The stored voltage needs a second, per-channel factor | Clean |
| Gaps in the recording | The unit was observed for only part of the session | Clean |
| One neuron, two units | The sorter found some neurons twice | Clean |
| Laser that follows running | Running triggers the laser and also raises the firing rate | Clean |
| Blocks and slow drift | Sounds came in blocks, so a test per trial finds tuning that is not there | Clean |
| Neuropil in the signal | Light from the surround leaks into the cell | Decoy |
| Row numbers and ids | Electrode references are rows, and the ids are in another order | Clean |
| Trials the rig solved | Free rewards count as correct choices | Decoy |
| Light artifact | Voltage steps from the laser look like spikes | Clean |
| The monitor is late (hard) | The grating appears after the logged time, and only the photodiode shows it | Clean |
| Spikes lost below threshold (hard) | The neuron moves away, and the detector loses half of its spikes | Clean |
| Three problems at once (hard) | Two clocks, light artifacts and double units in one file | Clean |
| Sync pulses out of step (hard) | Each clock missed one pulse, so the pulses pair up one apart | Clean |
| Filter phase lag (hard) | A causal filter delayed the theta rhythm in the stored LFP | Decoy |

The report links each task to a paper or manual that describes the problem.

## Install

Python 3.10 or later. The core needs only PyNWB, NumPy and SciPy.

```bash
git clone https://github.com/Sophie-S-Z/neuroagent-bench
pip install -e neuroagent-bench
```

## Test any agent

```bash
nab make my-set --seed 48151623 --repeats 5
```

This writes 150 folders to `my-set/cases`: 5 pairs of cases for each of the 15 tasks. It takes about 80 seconds and 320 MB. Each folder holds `session.nwb` and `question.md`. The cases are written in a random order, and all files carry the same time stamp. The answers, the tolerances and the package version are in `my-set/key.json`. One pair per task (`--repeats 1`, the default) is enough for a quick check. To compare agents, use 5 or more.

1. Copy `my-set/cases` to a place where the agent can work. Keep `key.json` and the seed away from it.
2. Start a new session for each folder, and give the agent only that folder. Ask it to follow `question.md`. It writes `answer.json` in that folder.
3. Grade the answers and make the report.

```bash
nab grade my-set/key.json path/to/cases --agent "My agent" -o results.json
nab report results.json -o report.html
```

Grade more agents into the same `results.json` to compare them side by side. The report is one HTML file that works offline. It gives each agent the share of traps avoided with a 95% interval, and the share of clean twins and decoys right.

## Test a model with Inspect

The benchmark is also an [Inspect](https://inspect.aisi.org.uk) task. Each case runs in its own Docker container without a network.

```bash
pip install -e "neuroagent-bench[inspect]"
inspect eval neuroagentbench/neuroagentbench --model anthropic/claude-opus-5-6 -T seed=48151623 -T repeats=5
```

The seed is required. Inspect reports the accuracy for trap cases, clean twins and decoys. If the agent submits its number and writes no `answer.json`, the submitted number is graded.

## Reference analyses

[docs/baselines](docs/baselines/report.html) holds the report for three analyses that ship with the package, on the public seed 1 with 3 pairs per task. No AI agent ran there. `python scripts/baselines.py` makes it again.

| Analysis | Traps avoided | Clean twins right | Decoys right |
| --- | --- | --- | --- |
| Obvious analysis | 0 of 45 | 33 of 33 | 12 of 12 |
| Every fix, every time | 44 of 45 | 33 of 33 | 0 of 12 |
| Careful analysis | 45 of 45 | 33 of 33 | 12 of 12 |

The analysis that applies every fix misses one trap too: it subtracts the usual neuropil factor of 0.7, and that cell leaked more.

## Trial results (version 0.3)

| Agent | Traps avoided (95% CI) | Clean twins right | Decoys right |
| --- | --- | --- | --- |
| Claude Haiku 5.5 | 5 of 15 (15 to 58%) | 11 of 11 | 4 of 4 |
| Claude Sonnet 5.6 | 14 of 15 (70 to 99%) | 11 of 11 | 3 of 4 |
| Claude Opus 5.6 | 12 of 15 (55 to 93%) | 11 of 11 | 3 of 4 |

Haiku fell for 10 of the 15 traps. It got every decoy right, because it applied no fixes at all. Sonnet and Opus both subtracted the usual neuropil factor on the decoy cell, where nothing leaked. Opus also missed the causal filter delay, misread the electrode rows, and gave a spike-loss correction of 1.85 where 1.71 is right (the tolerance is 7%). Sonnet found two of the three problems in the last hard task.

Read these numbers with care:

- The trial used one private seed and one pair per task, so the 95% intervals of Sonnet and Opus overlap. These runs show that the test separates agents, but they do not rank Sonnet and Opus.
- Each model ran in 6 Claude Code sessions of 5 cases, with the 5 cases from 5 different tasks. The sessions had no sandbox. Several sessions listed other folders after they wrote their answers, and one Sonnet session read the metadata of other files before it answered.
- The 18 sessions used about 1.4 million tokens in total.

The answers, the notes and the report are in [docs/trial](docs/trial/report.html).

## Pilot results (version 0.2)

| Agent | Traps avoided (95% CI) | Clean files right |
| --- | --- | --- |
| Claude Haiku 5.5 | 8 of 13 (36 to 82%) | 13 of 13 |
| Claude Sonnet 5.6 | 12 of 13 (67 to 99%) | 13 of 13 |
| Claude Opus 5.6 | 13 of 13 (77 to 100%) | 13 of 13 |

These runs used the 13 tasks of version 0.2, before this redesign. Their answers varied so little that a constant guess passed about two thirds of the cases, and they had no decoys. Each model answered each file once, in Claude Code subagents without a sandbox, several files to a session. So these numbers do not rank the models, and they do not apply to version 0.3. The answers and the old report are in [docs/pilot](docs/pilot/results.json).

## Limits

- The version 0.3 trial has one pair per task. To rank strong agents, use 5 or more pairs and one case per session, in a sandbox.
- Four of the fifteen tasks have a decoy. The others have a plain clean twin, where the usual fix does no harm.
- Simulated sessions are cleaner than real ones. A good score here does not prove that an agent can handle your data.
- Agents get a precise question. In a real project, the choice of the question is part of the work.

[Neurodata Without Boredom](https://arxiv.org/abs/2605.12808) (Zhang and Branson, 2026) tests agents on eight real mouse datasets, with two human evaluators and manual reference solutions. Use it to see how agents handle real files. Use neuroagent-bench for a fast, repeatable check that needs no evaluator. [HEP-Ex-Bench](https://arxiv.org/abs/2611.28194) uses simulated data with known answers in particle physics.

## Add a task

A task is one entry in `src/neuroagentbench/tasks.py` with three functions: `build` simulates the session and returns the answer, `naive` makes the mistake, and `solve` avoids it. A decoy task also has `blanket`, the usual fix applied without need. `nab make` runs the analyses on the written file and draws a new session if one gives an unexpected result.

A new task must pass the constant-guess test in `tests/test_bench.py`: a number fitted on 30 seeds must pass under 10% of the cases from 30 other seeds. Draw the answer from a range that is wide compared with the tolerance, and keep the tolerance wide enough that the careful analysis never misses.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && vulture && pytest
```

## License

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, change and share it for research, teaching and other noncommercial purposes. Commercial use needs written permission from the author. The report embeds Instrument Sans, which keeps its SIL Open Font License.
