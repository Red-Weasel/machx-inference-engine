#!/usr/bin/env python3
"""Check a dedicated, idle, cache-enabled `ie serve --parallel 2` over loopback.

  python3 tools/serve_lane_regression.py --port 11436
  python3 tools/serve_lane_regression.py --port 11436 --stop-replace

The optional second scenario needs exactly two lanes. Close a live SSE response
once both lanes are decoding. Observe the slot release with the other request
still running, submit a cold replacement, then replay it for a cache hit.

Client only: never starts, reconfigures, or stops the server. After clean A/B
references and six different warmups, start A. Send B one second later while
A is decoding. B has a new prefix; verify at least 128 fresh prefill tokens.
Require exact known answers, server-observed overlap, and cache reuse on A. Keep other clients
off this test port: /health counters are process-wide. Exit 0 only on PASS.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import secrets
import sys
import time


ANSWERS = ('The blue notebook is on the second shelf beside the small brass clock. '
           'Its first page lists the names of the people who helped repair the old library after the storm. '
           'On the next page there is a map showing where each box of books was stored during the repairs. '
           'A folded letter near the back thanks the volunteers who carried the boxes into the hall. '
           'The last page is blank except for the date when the library opened its doors again.',
           'The green umbrella is by the front door beneath the wooden coat rack.')


class Failure(Exception):
    pass


def client(port):
    def request(path, body=None):
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=90 if body else 5)
        try:
            c.request('POST' if body else 'GET', path, json.dumps(body) if body else None,
                      {'Content-Type': 'application/json'} if body else {})
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                raise Failure(f'{path}: HTTP {r.status}: {data[:500]!r}')
            return json.loads(data)
        finally:
            c.close()
    return request


def payload(model, answer, tag, rows):
    # Start the cacheable system prefix differently per case and run. Give even
    # block-granular caches enough tokens for a hit beyond the template header.
    system = (f'{tag} filing test. The exact answer is: {answer}\n'
              + '\n'.join(f'Record {i} was reviewed and has no bearing on the answer.' for i in range(rows)))
    return {'model': model, 'messages': [{'role': 'system', 'content': system},
            {'role': 'user', 'content': 'Copy the exact answer from the filing test. Output only that answer, verbatim.'}],
            'temperature': 0, 'seed': 1234, 'max_tokens': 192, 'stream': False, 'enable_thinking': False}


def first_content(response, deadline):
    # http.client removes HTTP chunk framing. A data event may carry arbitrary
    # text (or just a role); never use event/byte counts as token counts.
    while time.monotonic() < deadline:
        line = response.readline(65537)
        if not line or len(line) > 65536:
            raise Failure('EOF or oversized SSE line before visible output')
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        choice = json.loads(data)['choices'][0]
        if choice.get('finish_reason') is not None:
            break
        text = choice['delta'].get('content')
        if isinstance(text, str) and text.strip():
            return text
    raise Failure('no unfinished visible content before Stop')


@contextmanager
def streaming(port, body):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=90)
    try:
        c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        with c.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != 'text/event-stream':
                raise Failure(f'expected streaming HTTP 200, got {response.status} {response.getheader("Content-Type")}')
            yield response
    finally:
        c.close()


def stop_replace(request, stream, model, tag, check, timeout):
    independent = payload(model, ANSWERS[0], 'Independent ' + tag, 14)
    replacement = payload(model, ANSWERS[1], 'Replacement ' + tag, 14)
    draft = payload(model, ' '.join([ANSWERS[0]] * 4), 'Draft ' + tag, 1)
    draft.update(stream=True, max_tokens=512)

    def wait_lanes(n, *pending):
        end = time.monotonic() + timeout
        while True:
            h = request('/health')
            counts = tuple(h.get(k) for k in ('inflight', 'lanes_active', 'decoding'))
            if (h.get('status') == 'ok' and h.get('queued') == 0 and counts == (n, n, n)
                    and (n == 2 or not any(task.done() for task in pending))):
                print(f'/health: inflight, active, decoding = {counts}', flush=True)
                return
            for task in pending:
                if task.done():
                    task.result()
                    raise Failure(f'request finished before observing {n} decoding lane(s)')
            if time.monotonic() >= end:
                raise Failure(f'timed out waiting for {n} decoding lane(s): {h}')
            time.sleep(0.025)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with stream(draft) as response:
            first_content(response, time.monotonic() + timeout)
            other = pool.submit(check, 'independent', independent, ANSWERS[0])
            wait_lanes(2, other)
        # No other client on this port, and no replacement admitted yet.
        wait_lanes(1, other)
        new = pool.submit(check, 'replacement', replacement, ANSWERS[1])
        wait_lanes(2, other, new)
        _, cold, fresh = new.result(timeout=timeout)
        other.result(timeout=timeout)
    if fresh < 128:
        raise Failure(f'replacement: only {fresh} fresh prefill tokens')
    cached = check('replacement replay', replacement, ANSWERS[1])[1]
    if cached < 32 or cached <= cold:
        raise Failure(f'replacement replay: insufficient cache reuse ({cold} -> {cached})')


def run(request, stagger=1.0, stream=None, timeout=90):
    h = request('/health')
    if h.get('status') != 'ok' or h.get('parallel', 0) < 2 or (h.get('queued'), h.get('inflight')) != (0, 0):
        raise Failure(f'need healthy, idle, dedicated parallel >= 2 server: {h}')
    model = request('/v1/models')['data'][0]['id']
    run_id = secrets.token_hex(5)
    if 'decoding' not in h:
        raise Failure('this staggered gate requires /health decoding telemetry')
    a = payload(model, ANSWERS[0], 'Blue ' + run_id, 14)
    b_ref = payload(model, ANSWERS[1], 'Reference ' + secrets.token_hex(5), 14)
    b = payload(model, ANSWERS[1], 'Green ' + run_id, 14)
    print(f'model={model} run={run_id}', flush=True)

    def check(label, body, expected):
        result = request('/v1/chat/completions', body)
        choice, usage = result['choices'][0], result['usage']
        text, finish = choice['message']['content'], choice['finish_reason']
        lane = usage.get('ie', {}).get('lane')
        cached, prompt = usage['prompt_tokens_details']['cached_tokens'], usage['prompt_tokens']
        print(f'{label}: lane={lane} cached={cached}/{prompt} finish={finish} content={text!r}', flush=True)
        if text != expected or finish != 'stop':
            raise Failure(f'{label}: expected {expected!r} with finish=stop')
        if type(prompt) != int or type(cached) != int or not (0 <= cached <= prompt and prompt > 0):
            raise Failure(f'{label}: invalid cache accounting {cached}/{prompt}')
        if lane is not None and (type(lane) != int or lane < 0):
            raise Failure(f'{label}: invalid lane ID {lane!r}')
        return lane, cached, prompt - cached

    if stream is not None:
        if h.get('parallel') != 2 or h.get('lanes_active') != 0:
            raise Failure('Stop/replace needs exactly two lanes and idle lanes_active telemetry')
        return stop_replace(request, stream, model, run_id, check, timeout)

    cold_a = check('solo A', a, ANSWERS[0])[1]
    check('solo B', b_ref, ANSWERS[1])
    for i, word in enumerate(('Copper', 'Jade', 'Silver', 'Gold', 'Pearl', 'Quartz')):
        warm = payload(model, word, f'{word} {run_id}', 2 * i + 1)
        check(f'warm {i + 1}', warm, word)

    peak_inflight = peak_active = 0
    has_active = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        started = time.monotonic()
        first = pool.submit(check, 'pair A', a, ANSWERS[0])
        while True:
            if first.done():
                first.result()
                raise Failure('A finished before the staggered arrival')
            sample = request('/health')
            if sample.get('decoding') == 1 and time.monotonic() - started >= stagger:
                break
            time.sleep(0.025)
        print(f'B dispatch: A decoding, stagger={time.monotonic() - started:.3f}s', flush=True)
        pair = [first, pool.submit(check, 'pair B', b, ANSWERS[1])]
        while not all(f.done() for f in pair):
            sample = request('/health')
            peak_inflight = max(peak_inflight, sample['inflight'])
            if 'lanes_active' in sample:
                has_active = True
                peak_active = max(peak_active, sample['lanes_active'])
            time.sleep(0.025)
        lanes = [f.result()[0] for f in pair]
        fresh_b = pair[1].result()[2]
        if fresh_b < 128:
            raise Failure(f'pair B prefill not exercised: {fresh_b} fresh tokens, need >=128')
    print(f'pair: peak_inflight={peak_inflight} peak_lanes_active={peak_active if has_active else None} lane_ids={lanes}', flush=True)
    have_ids = all(n is not None for n in lanes)
    if (peak_inflight != 2 or (has_active and peak_active != 2) or (have_ids and lanes[0] == lanes[1])
            or not (has_active or have_ids)):
        raise Failure('two simultaneous slots not proven; client concurrency alone does not count')
    cached = check('repeat A', a, ANSWERS[0])[1]
    if cached < 32 or cached <= cold_a:
        raise Failure(f'repeat A: need >=32 cached tokens and more than solo A ({cold_a}); got {cached}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', required=True, type=int, help='dedicated loopback test port (not daily port 11435)')
    ap.add_argument('--stop-replace', action='store_true', help='run the incremental Stop/replacement scenario instead')
    args = ap.parse_args()
    if not 1 <= args.port <= 65535 or args.port in (11434, 11435):
        ap.error('choose a dedicated test port, not 11434/11435')
    try:
        stream = (lambda body: streaming(args.port, body)) if args.stop_replace else None
        run(client(args.port), stream=stream)
    except (Failure, KeyError, IndexError, TypeError, AttributeError, OSError, ValueError, http.client.HTTPException) as e:
        print(f'FAIL: {e}', file=sys.stderr)
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
