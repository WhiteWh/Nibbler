# gen_flash_next.py - the Flash-Next goldens for chat_tests (tests/golden/flash_next): every chat request of the Basalt
# goldens (tests/golden/basalt, the prompt-only part) plus cases for the format's own rules, rendered by the model's
# own chat_template.jinja (jinja2) and tokenized by its tokenizer.json (tokenizers), so the C++ encoder of a
# NIBBLER_MODEL_FLASH_NEXT build is checked against the reference implementation, not against itself.
#   python -I gen_flash_next.py <Qwen3.8-Flash-Next model folder>     (needs jinja2 and tokenizers; deterministic)
# Nibbler's choices the template leaves open: reasoning_effort off / none / minimal -> enable_thinking false; low ->
# "low"; medium / high -> "medium" (no sentence); xhigh / max / unset -> "xhigh" (the server's default effort).
# tool_choice "none" takes the tools out (as the server does). Requests the template cannot render are left out.
import glob
import json
import os
import sys

import jinja2
import tokenizers

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, 'tests', 'golden', 'flash_next')
OFF = {'none', 'off', 'minimal', 'disabled', 'false', 'no_think'}

W = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather in a city',
                                      'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                                                     'required': ['city']}}}
R = {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file',
                                      'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'},
                                                                                      'limit': {'type': 'integer'}}}}}
OWN = [   # the format's own rules: effort sentences, thinking off, a leading system turn, tools, calls, tool results
    ('plain', {'messages': [{'role': 'user', 'content': 'What is 17*23?'}]}),
    ('off_trim', {'messages': [{'role': 'user', 'content': '  hi  '}], 'reasoning_effort': 'none'}),
    ('low', {'messages': [{'role': 'user', 'content': 'hi'}], 'reasoning_effort': 'low'}),
    ('medium', {'messages': [{'role': 'user', 'content': 'hi'}], 'reasoning_effort': 'medium'}),
    ('max_system', {'messages': [{'role': 'system', 'content': 'Be brief.\n'}, {'role': 'user', 'content': 'hi'}],
                    'reasoning_effort': 'max'}),
    ('multi_turn', {'messages': [{'role': 'user', 'content': 'a'},
                                 {'role': 'assistant', 'content': 'b', 'reasoning_content': 'think b'},
                                 {'role': 'user', 'content': 'c'}]}),
    ('tools', {'messages': [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'Weather in Oslo?'}],
               'tools': [W, R]}),
    ('tools_off', {'messages': [{'role': 'user', 'content': 'x'}], 'tools': [W], 'reasoning_effort': 'none'}),
    ('two_calls', {'messages': [
        {'role': 'user', 'content': 'Weather in Oslo and the file?'},
        {'role': 'assistant', 'content': 'Looking.', 'reasoning_content': 'two calls',
         'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Oslo"}'}},
                        {'id': 'c2', 'type': 'function',
                         'function': {'name': 'read_file', 'arguments': '{"path": "/a.txt", "limit": 5}'}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '-5, snow'},
        {'role': 'tool', 'tool_call_id': 'c2', 'content': 'hello\n'}], 'tools': [W, R]}),
    ('call_then_answer', {'messages': [
        {'role': 'user', 'content': 'w'},
        {'role': 'assistant', 'content': '',
         'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Rome"}'}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '+20'}, {'role': 'assistant', 'content': 'Warm.'},
        {'role': 'user', 'content': 'thanks'}], 'tools': [W]}),
]


def template(model):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson'] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(m):
        raise ValueError(m)
    env.globals['raise_exception'] = raise_exception
    return env.from_string(open(os.path.join(model, 'chat_template.jinja'), encoding='utf-8').read())


def kwargs(body):
    kw = {}
    e = body.get('reasoning_effort')
    e = '' if e is None else str(e).strip().lower()
    if e in OFF:
        kw['enable_thinking'] = False
    elif e == 'low':
        kw['reasoning_effort'] = 'low'
    elif e in ('medium', 'high'):
        kw['reasoning_effort'] = 'medium'
    else:
        kw['reasoning_effort'] = 'xhigh'
    tools = body.get('tools')
    if tools and body.get('tool_choice') != 'none':
        kw['tools'] = tools
    return kw


def render(T, body):
    msgs = json.loads(json.dumps(body['messages']))
    for m in msgs:
        for c in m.get('tool_calls') or []:
            if isinstance(c['function'].get('arguments'), str):
                c['function']['arguments'] = json.loads(c['function']['arguments'])
    return T.render(messages=msgs, add_generation_prompt=True, **kwargs(body))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__ if __doc__ else 'usage: python -I gen_flash_next.py <model folder>')
    model = sys.argv[1]
    T = template(model)
    tok = tokenizers.Tokenizer.from_file(os.path.join(model, 'tokenizer.json'))
    cases = []
    for path in sorted(glob.glob(os.path.join(REPO, 'tests', 'golden', 'basalt', '*', '*.json'))):
        body = json.load(open(path, encoding='utf-8'))['request']['body']
        if 'messages' not in body:
            continue
        rel = os.path.relpath(path, os.path.join(REPO, 'tests', 'golden', 'basalt')).replace(os.sep, '/')
        cases.append(('basalt/' + rel[:-5], body))
    cases += [('own/' + n, b) for n, b in OWN]
    os.makedirs(OUT, exist_ok=True)
    out = []
    for name, body in cases:
        text = render(T, body)
        ids = tok.encode(text, add_special_tokens=False).ids
        out.append({'name': name, 'request': body, 'prompt': {'text': text, 'token_ids': ids}})
    with open(os.path.join(OUT, 'cases.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print(f'{len(out)} cases -> tests/golden/flash_next/cases.json')


if __name__ == '__main__':
    main()
