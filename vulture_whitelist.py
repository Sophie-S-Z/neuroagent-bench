"""Names that vulture reports as unused but that are used. Run `vulture` from the project root."""

from neuroagentbench.tasks import Task

# report.py reads these fields with getattr
Task.title
Task.remedy
Task.source
Task.hard
Task.decoy

# PyNWB writes the attribute that _session sets
_ = object()
_.subject
