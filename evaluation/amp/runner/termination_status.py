"""Separate a blocked post-budget report from a provider/bridge failure."""
import json

def classify(ep,records,max_calls):
    events=[json.loads(s) for s in (ep/'trace/agent.jsonl').read_text().splitlines() if s.strip()]
    ends=[e.get('data',{}).get('end_reason') for e in events if e.get('kind')=='agent.run.end']
    errors=[e.get('data',{}) for e in events if e.get('kind')=='agent.llm.error']
    limits=[e.get('data',{}) for e in events if e.get('kind')=='agent.limit']
    end=ends[-1] if ends else None
    transport_ok=bool(records) and all(r.get('returncode')==0 and r.get('transport_valid') for r in records)
    attempts=len(list((ep/'transport').glob('*/events.jsonl')))
    budget=(end=='api_error' and len(records)==max_calls and attempts==max_calls and transport_ok
            and any(e.get('turn')==max_calls and e.get('limit')==f'turn limit ({max_calls} turns)' for e in limits)
            and bool(errors) and all(e.get('error')=='Development transport call/wall cap reached' and e.get('turn',0)>max_calls for e in errors))
    return {'agent_end_reason':end,'budget_exhausted':budget,'termination_reason':'model_call_budget' if budget else end,
            'model_transport_ok':transport_ok and (end!='api_error' or budget)}
