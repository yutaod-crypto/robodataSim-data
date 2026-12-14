"""Retry only provably uncompleted model requests; never execute robot tools here."""
from pathlib import Path
import json
import time
import re

DELAYS = (15, 30, 60, 120, 240, 300, 300)


def capacity_backoff(folder):
    try:stderr=(folder/'stderr.log').read_text(errors='replace')
    except OSError:return 0
    if 'model is at capacity' not in stderr.lower():return 0
    waits=re.findall(r'in ([0-9.]+)s',stderr)
    return max(60, min(3600, float(waits[-1])+1)) if waits else 360


def transient_failure(folder):
    """Fail closed on completed/partial model output and non-transient errors."""
    try:
        record = json.loads((folder / 'record.json').read_text())
        events = [json.loads(s) for s in (folder / 'events.jsonl').read_text().splitlines() if s.strip()]
    except (OSError, ValueError):
        return False
    if record.get('transport_valid') or record.get('raw_cumulative_usage'):
        return False
    if any(e.get('type') == 'turn.completed' or
           (e.get('type') in ('item.completed', 'item.started') and
            e.get('item', {}).get('type') not in ('reasoning', 'error')) for e in events):
        return False
    if record.get('interrupted') and not record.get('retryable_abort'):
        return False
    if capacity_backoff(folder) or record.get('retryable_abort'):
        return True
    errors = ' '.join(json.dumps(e).lower() for e in events
                      if e.get('type') in ('error', 'turn.failed'))
    return any(s in errors for s in ('429', 'too many requests', '502', '503', '504',
                                    'connection reset', 'temporarily unavailable'))


class RecoveryMixin:
    retry_delays = DELAYS

    def create(self, **kwargs):
        # The retained AMP messages and simulator are unchanged throughout retries.
        from amp.agents.llm.base import LLMError, Aborted
        for attempt in range(len(self.retry_delays) + 1):
            try:
                result = self._create_once(**kwargs)
                (self.log_dir / 'recovery_status.json').write_text(json.dumps({
                    'stage': 'recovered' if attempt else 'healthy', 'updated': time.time(),
                    'request_attempts': attempt + 1}))
                return result
            except LLMError:
                folder = getattr(self, 'request_folder', None)
                if folder is None or not transient_failure(folder) or attempt == len(self.retry_delays):
                    raise
                delay = max(self.retry_delays[attempt],capacity_backoff(folder))
                limit = min(self.end_time, self.deadline or float('inf'))
                if time.monotonic() + delay >= limit:
                    raise
                archive = self.log_dir / 'retry_attempts'
                archive.mkdir(exist_ok=True)
                folder.rename(archive / folder.name)
                status = {'stage': 'provider_backoff', 'updated': time.time(),
                          'retry_number': attempt + 1, 'wait_seconds': delay,
                          'failed_request': folder.name, 'no_tool_executed': True}
                (self.log_dir / 'recovery_status.json').write_text(json.dumps(status))
                with (self.log_dir / 'recovery_events.jsonl').open('a') as out:
                    out.write(json.dumps(status) + '\n')
                # Discard only the failed transport session. Rebuild from the same
                # retained AMP history, so an uncertain failed prompt is not appended twice.
                self.session = None
                self.calls -= 1  # No model decision was returned; log network attempts separately.
                wake = time.monotonic() + delay
                while time.monotonic() < wake:
                    why = self.should_abort() if self.should_abort else None
                    if why or time.monotonic() >= limit:
                        raise Aborted(str(why or 'Episode wall deadline during transport backoff'))
                    time.sleep(min(.25, max(0, wake - time.monotonic())))
