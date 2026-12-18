"""Task-specific model selection (docs/model_selection/PROTOCOL.md).

`tasks` lists every economic task and the evidence for it, `registry` keeps every recorded search
trial and evaluation in one SQLite file, `assign` turns the second model arena's records into a
versioned task-to-model assignment, `router` answers "which model for this task" from that
assignment or says there is not enough evidence, and `monitor` reports the progress of a running
search from its own files without touching it.
"""
