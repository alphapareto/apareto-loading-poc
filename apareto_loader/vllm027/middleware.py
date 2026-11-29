"""Validate selected request controls before native vllm_xargs transport, and attach the server's think-end
ladder to thinking requests."""
import json
import threading
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


def request_controls(body, config):
    if not isinstance(body,dict):raise ValueError('Request body must be a JSON object')
    extra=dict(body.get('vllm_xargs') or {})
    for name in ('select','expert_budget'):
        if name in body:
            if name in extra and extra[name]!=body[name]:raise ValueError(f'Conflicting {name} values')
            extra[name]=body.pop(name)
    selected=extra.get('select',True)
    budget=extra.get('expert_budget',config['budget'])
    # Nudging is the server's (--ladder): its configuration is built here from the server's spec and is never taken
    # from a client, whose values would reach the sampling step of a batch shared with other requests.
    for name in ('ladder','session'):
        if name in extra:
            raise ValueError(f'{name} is set by the server and cannot be supplied in a request')
    if selected is not True:raise ValueError('This server selects every request; select=false is not served')
    if budget!=config['budget']:
        raise ValueError(f"This server serves the budget it was started with ({config['budget']}); got {budget!r}")
    if (body.get('chat_template_kwargs') or {}).get('enable_thinking',True) is False:
        raise ValueError('This server serves thinking requests only; enable_thinking=false is not served')
    if isinstance(body.get('prompt'),list):
        prompt=body['prompt']
        if prompt and all(type(token) is int for token in prompt) and len(prompt)<8:
            raise ValueError('Selected prompts require at least eight token IDs')
    body['vllm_xargs']={**extra,'select':selected,'expert_budget':budget}
    return body


_LADDER = {'lock': threading.Lock(), 'path': None, 'spec': None, 'config': None}
_TOKENIZER = {'lock': threading.Lock(), 'tokenizer': None, 'tail': None}


def _tokenizer(model_config):
    """The served tokenizer and the token IDs a thinking-on generation prompt ends with, once per server."""
    with _TOKENIZER['lock']:
        if _TOKENIZER['tokenizer'] is None:
            from transformers import AutoTokenizer
            from apareto_loader.think import think_prompt_tail
            tokenizer = AutoTokenizer.from_pretrained(model_config.tokenizer, revision=model_config.tokenizer_revision,
                                                      trust_remote_code=model_config.trust_remote_code)
            _TOKENIZER.update(tokenizer=tokenizer, tail=list(think_prompt_tail(tokenizer)))
        return _TOKENIZER['tokenizer'], _TOKENIZER['tail']


def check_raw_prompt(body, model_config):
    """A /v1/completions prompt is served only if it ends in the thinking-on generation prompt. The worker checks
    the same on the tokens it is given; refusing here answers the client with 400 before anything is scheduled."""
    prompt = body.get('prompt')
    if prompt is None:
        return
    tokenizer, tail = _tokenizer(model_config)
    if isinstance(prompt, str) or (isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt)):
        prompts = [prompt]
    elif isinstance(prompt, list):
        prompts = prompt
    else:
        raise ValueError('prompt must be a string, a list of token IDs, or a list of those')
    for item in prompts:
        if isinstance(item, str):
            ids = tokenizer(item, add_special_tokens=False).input_ids
        elif isinstance(item, list) and all(type(t) is int for t in item):
            ids = item
        else:
            raise ValueError('prompt must be a string, a list of token IDs, or a list of those')
        if list(ids[-len(tail):]) != tail:
            raise ValueError('This server serves thinking requests only: render the prompt with thinking on '
                             '(it must end in the chat template\'s thinking-on generation prompt)')


def _ladder_config(path, model_config):
    """The engine config built from the ladder spec and the served tokenizer, once per server (the token sets scan
    the whole vocabulary)."""
    with _LADDER['lock']:
        if _LADDER['path'] != path:
            from apareto_loader.ladder_spec import build_config
            spec = json.loads(open(path).read())
            tokenizer = _tokenizer(model_config)[0]
            # The reserve check needs a generation cap; it is repeated per request against the request's own cap.
            cap = spec['final']['at_tok'] + spec['final_wait'] + spec['min_answer_reserve']
            _LADDER.update(path=path, spec=spec, config=build_config(spec, tokenizer, cap))
        return _LADDER['spec'], _LADDER['config']


def attach_ladder(body, path, vllm_config, header_id=None):
    """A chat request with thinking on (the template's default) gets the ladder in vllm_xargs, unless its
    generation cap leaves less than the spec's answer reserve after the forced think-end.

    The ladder's log names the request. vLLM builds a chat request's id from the X-Request-Id header, else from the
    body's `request_id`, else at random; a request with neither gets a `request_id` here, so the id is known now."""
    if body.get('messages') is None:
        return body
    if (body.get('chat_template_kwargs') or {}).get('enable_thinking', True) is False:
        return body
    from apareto_loader.ladder_spec import wire
    spec, config = _ladder_config(path, vllm_config.model_config)
    cap = body.get('max_completion_tokens') or body.get('max_tokens') or vllm_config.model_config.max_model_len
    if int(cap) - spec['final']['at_tok'] - spec['final_wait'] < spec['min_answer_reserve']:
        return body
    if header_id is None and not body.get('request_id'):
        body['request_id'] = f'{uuid.uuid4().int & (1 << 64) - 1:016x}'
    session = f"chatcmpl-{header_id if header_id is not None else body['request_id']}"
    body['vllm_xargs'] = {**(body.get('vllm_xargs') or {}), 'ladder': wire(config), 'session': session}
    return body


class BankControlMiddleware(BaseHTTPMiddleware):
    async def dispatch(self,request,call_next):
        if request.method=='POST' and request.url.path in ('/v1/completions','/v1/chat/completions'):
            try:
                config=request.app.state.vllm_config.additional_config['apareto']
                body=request_controls(await request.json(),config)
                if request.url.path=='/v1/completions':
                    check_raw_prompt(body,request.app.state.vllm_config.model_config)
                if config.get('ladder'):
                    body=attach_ladder(body,config['ladder'],request.app.state.vllm_config,
                                       request.headers.get('X-Request-Id'))
                request._body=json.dumps(body).encode()
            except (ValueError,TypeError) as error:
                return JSONResponse({'error':{'message':str(error),'type':'invalid_request_error'}},status_code=400)
        return await call_next(request)
