#!/usr/bin/env python3
"""Two warm chat streams on an idle, dedicated loopback ie serve. Measures HTTP wall time; no lifecycle changes.

Example: python3 tools/q27_warm_pair.py --port 11436 --records 1950 --tokens 240 --stagger-ms 200
Repeat at --reverse on the same server, then restart with the comparison kernel. Keep flags and file fixed.
"""
import argparse
import concurrent.futures as futures
import hashlib
import http.client
import json
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--lanes', type=int, choices=(2, 3, 4), default=2)
    p.add_argument('--records', type=int, default=1950)
    p.add_argument('--tokens', type=int, default=240)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--varied', action='store_true', help='request varied prose rather than the default code/audit mix')
    p.add_argument('--stagger-ms', type=int, default=200)
    p.add_argument('--reverse', action='store_true')
    a = p.parse_args()
    if a.port in (11434, 11435) or not 1 <= a.port <= 65535:
        p.error('use a dedicated test port, not the daily engine')
    if not 1 <= a.records <= 3500 or not 8 <= a.tokens <= 512 or not 0 <= a.stagger_ms <= 1000:
        p.error('records 1..3500, tokens 8..512, stagger 0..1000 ms')

    def get(path):
        c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=5)
        try:
            c.request('GET', path)
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f'{path}: HTTP {r.status}')
            return json.load(r)
        finally:
            c.close()

    h = get('/health')
    if h.get('status') != 'ok' or h.get('parallel', 0) < a.lanes or h.get('inflight') != 0 or h.get('queued') != 0:
        raise RuntimeError('require a healthy idle server with at least two slots')
    model = get('/v1/models')['data'][0]['id']
    bodies = []
    cases = [('Amber', 'Write a detailed Python module to index these records and support queries.'),
             ('Green', 'Write a detailed guide to auditing a warehouse inventory with examples.'),
             ('Blue', 'Explain how to check this inventory and write example SQL queries.'),
             ('Red', 'Write a lengthy Markdown report with tables showing how to interpret these records.')]
    if not 0 <= a.temperature <= 1.5:
        p.error('temperature must be 0..1.5')
    for word, question in cases[:a.lanes]:
        if a.varied:
            question = 'Write an imaginative story using the inventory as inspiration. Vary the sentence structures and vocabulary throughout; avoid stock phrases.'
        rows = '\n'.join(f'{word} record {i}: bin checked; stock count unchanged.' for i in range(a.records))
        body = {'model': model, 'messages': [{'role': 'user', 'content': f'{word} ledger\n{rows}\nEnd of records. {question}'}],
                'temperature': a.temperature, 'seed': 7, 'chat_template_kwargs': {'enable_thinking': False}}
        bodies.append(body)

    def run(slot, stream):
        c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=150)
        try:
            body = dict(bodies[slot], stream=stream, max_tokens=a.tokens if stream else 1)
            if stream:
                body['stream_options'] = {'include_usage': True}
            c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f'completion: HTTP {r.status}')
            if not stream:
                return json.load(r)['usage']['prompt_tokens']
            digest, first, last, usage = hashlib.sha256(), None, None, None
            done = False
            for line in r:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    done = True
                    break
                chunk = json.loads(data)
                usage = chunk.get('usage') or usage
                for choice in chunk.get('choices', []):
                    text = choice.get('delta', {}).get('content') or ''
                    if text:
                        last = time.monotonic()
                        if first is None:
                            first = last
                        digest.update(text.encode())
            if not done or first is None or usage is None:
                raise RuntimeError('incomplete stream or usage')
            return {'first': first, 'last': last, 'hash': digest.hexdigest(), 'usage': usage}
        finally:
            c.close()

    primes = [run(k, False) for k in range(a.lanes)]
    order = list(range(a.lanes))
    if a.reverse:
        order.reverse()
    with futures.ThreadPoolExecutor(max_workers=a.lanes) as ex:
        start = time.monotonic()
        inflight = []
        for k in order:
            if inflight:
                time.sleep(a.stagger_ms / 1000)
            inflight.append(ex.submit(run, k, True))
        pair = [f.result() for f in inflight]
        duration = time.monotonic() - start
    overlap = min(r['last'] for r in pair) - max(r['first'] for r in pair)
    if overlap <= 0:
        raise RuntimeError('streams did not overlap')
    lanes = []
    for k, r in zip(order, pair):
        u = r['usage']
        prompt, cached = u['prompt_tokens'], u['prompt_tokens_details']['cached_tokens']
        if prompt != primes[k] or not 0 < prompt - cached <= 16 or u['completion_tokens'] != a.tokens:
            raise RuntimeError(f'unusable warm-pair sample: slot {k}, {u}')
        lanes.append(u['ie']['lane'])
        print(f"slot={k} lane={lanes[-1]} cached={cached}/{prompt} completion={a.tokens} sha256={r['hash']}")
    if len(set(lanes)) != a.lanes:
        raise RuntimeError('requires different lane IDs')
    policy = get('/health').get('cluster_draft')
    if policy is not None:
        print('cluster_draft=' + json.dumps(policy, sort_keys=True))
    print(f'model={model} wall_s={duration:.3f} overlap_s={overlap:.3f} aggregate_wall_tok_s={a.lanes*a.tokens/duration:.2f}')


if __name__ == '__main__':
    main()
