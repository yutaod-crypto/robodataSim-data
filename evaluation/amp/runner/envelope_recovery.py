"""Turn malformed model arguments into ordinary, budgeted AMP tool errors."""
import json
MARKER='__amp_transport_error__'

def decode(text,tools):
    allowed={t['name'] for t in tools}
    try:
        choice=json.loads(text)
        if not isinstance(choice,dict):raise ValueError('Expected a JSON object')
        name=choice.get('tool_name')
        if name not in allowed:raise ValueError('Unknown tool name')
        args=json.loads(choice['arguments_json'])
        if not isinstance(args,dict):raise ValueError('Tool arguments must be a JSON object')
        message=choice.get('message','')
        if not isinstance(message,str):raise ValueError('message must be a string')
        return choice,name,args,message,None
    except (ValueError,KeyError,TypeError) as exc:
        # Never repair or execute any part of a malformed command.
        message='Tool call rejected: arguments_json must encode one valid JSON object. No tool or robot action was executed. Correct the tool call and submit it again.'
        raw={'invalid_model_output':text}
        return raw,tools[0]['name'],{MARKER:message,'raw_model_output':text},'',str(exc)

def install(loop):
    original=loop.Agent.dispatch
    def dispatch(self,tu):
        inp=tu.get('input')
        if isinstance(inp,dict) and MARKER in inp:
            message=inp[MARKER]
            return [{'type':'text','text':message}],True,{'error':message}
        return original(self,tu)
    loop.Agent.dispatch=dispatch
