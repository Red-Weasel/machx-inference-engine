#!/usr/bin/env python3
"""Regression against an already-running ie serve; never loads a model or executes a tool.

Run on a quiet tool-capable server with prompt cache, shared-prefix and tool guard
available (e.g. Qwen27 lanes, context >= 8192):
  python3 scripts/dream_bench/cache_tool_isolation.py --url http://127.0.0.1:11499
Specify --model ID on a multi-model endpoint. Exit 0 only with cache evidence.
"""
import argparse
import json
import sys
import urllib.request
import uuid

from toolcall_bench import fn


def require(condition, message):
    if not condition:
        raise ValueError(message)


# One unchanging catalog: changing tool_choice does NOT edit the rendered schema.
TEAMS = ['network', 'storage', 'payments', 'identity']
COLORS = ['red', 'blue', 'green', 'gold', 'pink', 'black', 'white', 'gray']
TOOLS = [fn('page_owner', 'Page the team responsible for the incident.',
            {'team': {'type': 'string', 'enum': TEAMS}}, ['team']),
         fn('set_priority', 'Set the severity of the incident.',
            {'level': {'type': 'string', 'enum': ['critical', 'routine']}}, ['level']),
         fn('assign_label', 'Assign any available color label.',
            {'color': {'type': 'string', 'enum': COLORS}}, ['color'])]
SYSTEM = ('You are the incident dispatcher. Consult the register; call exactly one appropriate tool. '
          'If a specific tool is required, supply its value for the requested incident.\n'
          + '\n'.join(f'Incident INC-{i:04d}: owner {TEAMS[i % 4]}; '
                      f'priority {"critical" if i % 3 == 0 else "routine"}.' for i in range(128)))


def read_stream(lines):
    name = arguments = ''
    finish = usage = None
    done = False
    for line in lines:
        line = line.decode().strip()
        if not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        require(not done, 'data after [DONE]')
        if payload == '[DONE]':
            done = True
            continue
        event = json.loads(payload)
        if event['choices'] == []:
            require(finish and usage is None, 'misplaced streaming usage')
            usage = event['usage']
            continue
        choice, = event['choices']
        require(choice['index'] == 0 and finish is None, 'unexpected stream choice after finish or wrong index')
        for tc in choice['delta'].get('tool_calls', []):
            require(tc['index'] == 0, 'expected exactly one streaming tool call')
            f = tc.get('function', {})
            name += f.get('name', '')
            arguments += f.get('arguments', '')
        finish = choice.get('finish_reason')
    require(done and usage, 'stream missing [DONE] or usage')
    return finish, name, arguments, usage


def exercise(model, send):
    # Prevent an endpoint left by a previous run from satisfying the shared-hit check.
    system = f"Dispatch session {uuid.uuid4().hex}.\n{SYSTEM}"
    def ask(label, prompt, choice, expected, key, allowed, seed=17, stream=False, warm=True):
        body = dict(model=model, messages=[dict(role='system', content=system), dict(role='user', content=prompt)],
                    tools=TOOLS, tool_choice=choice if choice == 'auto' else dict(type='function', function=dict(name=choice)),
                    ie_tool_guard=True, enable_thinking=False, temperature=1.6 if expected == 'assign_label' else 0.3,
                    seed=seed, top_p=1.0, min_p=0.0, max_tokens=256, stream=stream)
        if stream:
            body['stream_options'] = {'include_usage': True}
        try:
            finish, name, raw, usage = send(body)
            require(finish == 'tool_calls', f'finish_reason={finish!r}')
            args = json.loads(raw)
            require(name == expected and isinstance(args, dict) and set(args) == {key} and args[key] in allowed,
                    f'expected {expected}({key} in {allowed}), got {name}({args!r})')
            cached = usage['prompt_tokens_details']['cached_tokens']
            total = usage['prompt_tokens']
            require(type(cached) is int and type(total) is int and 0 <= cached <= total and total > 0,
                    f'invalid cache usage: {usage}')
            require(not warm or cached >= 512, f'no substantial shared-prefix hit ({cached}/{total})')
            print(f'{label}: {name} {args}; cached {cached}/{total}, seed {seed}, stream {stream}', flush=True)
            return args[key]
        except Exception as exc:
            raise RuntimeError(f'{label}: {exc}') from exc

    ask('prime/model choice', 'Page the owner of INC-0062.', 'auto', 'page_owner', 'team', ['payments'], warm=False)
    ask('shared/model choice', 'Set the priority of INC-0063.', 'auto', 'set_priority', 'level', ['critical'], stream=True)
    prompt = 'Process INC-0063 using the required incident action.'
    for tool, key, value, stream in [('page_owner', 'team', 'identity', False), ('set_priority', 'level', 'critical', True),
                                      ('page_owner', 'team', 'identity', True)]:
        ask('forced/' + tool, prompt, tool, tool, key, [value], stream=stream)

    def color(seed, stream=False):
        return ask('seed probe', 'Assign any color to INC-0063. All colors are equally suitable.',
                   'assign_label', 'assign_label', 'color', COLORS, seed, stream)

    first = color(11)
    for seed in range(12, 24):
        other = color(seed)
        if other != first:
            break
    else:
        raise ValueError('seed probe inconclusive: no distinct valid label in 13 seeds; cannot rule out answer reuse')
    require(color(11, True) == first and color(seed, True) == other, 'seeded answers changed on interleaved replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:11499')
    parser.add_argument('--model', help='served model ID; default: sole advertised model')
    opts = parser.parse_args()
    base = opts.url.rstrip('/') + '/v1'
    with urllib.request.urlopen(base + '/models', timeout=30) as response:
        ids = [m['id'] for m in json.load(response)['data']]
    model = opts.model or (ids[0] if len(ids) == 1 else None)
    require(model in ids, f'select an advertised --model from {ids}')
    print(f'Testing {model} at {base}', flush=True)

    def send(body):
        req = urllib.request.Request(base + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=300) as response:
            if body['stream']:
                return read_stream(response)
            obj = json.load(response)
            choice, = obj['choices']
            call, = choice['message']['tool_calls']
            f = call['function']
            return choice['finish_reason'], f['name'], f['arguments'], obj['usage']

    exercise(model, send)
    print('PASS shared-cache tool and seed isolation')


if __name__ == '__main__':
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f'FAIL: {exc}')
