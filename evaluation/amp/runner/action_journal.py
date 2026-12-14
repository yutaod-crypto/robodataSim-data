"""Evaluator-only incremental applied-action archive; no policy-visible data."""
import json
import os
from pathlib import Path
from contextlib import contextmanager

_applying = False
_shutdown_requested = False

def shutdown_handler(*_):
    global _shutdown_requested
    _shutdown_requested = True
    if not _applying:
        raise KeyboardInterrupt()

@contextmanager
def complete_action_before_shutdown():
    global _applying
    _applying = True
    try:
        yield
    finally:
        _applying = False
        if _shutdown_requested:
            raise KeyboardInterrupt()


class ActionJournal:
    def __init__(self, folder, q, *, state, context):
        from run_policy import MODEL, EFFORT, CONFIG
        self.path = Path(folder) / 'applied_actions.jsonl'
        self.stream = self.path.open('x', buffering=1)
        self.steps = 0
        self.write({'kind': 'initial', 'q': list(map(float, q)),
                    'policy_label': f"AMP1 HorizonLogic {MODEL} {EFFORT} {CONFIG['transport']}",
                    'schema_version': 2, 'dt': .05, 'state': state.tolist(), 'context': context})

    def write(self, value):
        self.stream.write(json.dumps(value, allow_nan=False) + '\n')
        self.stream.flush()

    def append(self, step, action, q, *, state, context):
        assert step == self.steps + 1
        self.write({'kind': 'applied', 'step': step,
                    'action': list(map(float, action)), 'q': list(map(float, q)), 'state': state.tolist(), 'context': context})
        self.steps = step

    def close(self):
        if not self.stream.closed:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()


def read_journal(path):
    entries = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert entries and entries[0]['kind'] == 'initial'
    steps = entries[1:]
    assert all(r['kind'] == 'applied' and r['step'] == i for i, r in enumerate(steps, 1))
    return entries[0], steps
