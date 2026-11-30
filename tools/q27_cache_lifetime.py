#!/usr/bin/env python3
"""Exercise a single-resident-snapshot cache while its source lane decodes.
Use only an idle dedicated two-lane Qwen27 server with IE_FLEET_CACHE_TRACE=1.
Pass --host-slot only when IE_QWEN35_LANES_COLD_PREFIX=1. Never manages a server.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import secrets
import time
from serve_lane_regression import client, Failure


def require(ok, message):
    if not ok:
        raise Failure(message)


def run(port, logfile, host):
    api = client(port)
    h = api('/health')
    require(h.get('status') == 'ok' and h['parallel'] == 2 and h['inflight'] == h['queued'] == 0,
            'requires idle dedicated parallel=2 server')
    model = api('/v1/models')['data'][0]['id']
    nonce = secrets.token_hex(6)
    def body(word, rows, long=False):
        task = (f'Begin with {word}. Then write a detailed 800-word practical guide to auditing a warehouse ledger. Do not stop early.' if long else
                f'Reply with only the ledger code: {word}')
        s = f'{word} {nonce} ledger.\n' + '\n'.join(f'{word} entry {i}: count checked.' for i in range(rows)) + '\n' + task
        return dict(model=model, messages=[dict(role='user', content=s)], temperature=0, seed=7,
                    max_tokens=224 if long else 12, enable_thinking=False)
    a, b, c = body('Amber', 112, True), body('Green', 139), body('Cyan', 161)
    def answer(req, word, long=False):
        r = api('/v1/chat/completions', req); ch = r['choices'][0]; u = r['usage']
        text = ch['message']['content']; prompt = u['prompt_tokens']; cached = u['prompt_tokens_details']['cached_tokens']
        require(0 <= cached < prompt and prompt > 512, f'{word}: invalid cache accounting {cached}/{prompt}')
        require((word.lower() in text.lower() and ch['finish_reason'] == 'length' and u['completion_tokens'] == 224) if long
                else (text == word and ch['finish_reason'] == 'stop'), f'{word}: unexpected output or finish')
        lane = u['ie']['lane']; print(f'{word}: {cached}/{prompt} cached; lane={lane} finish={ch["finish_reason"]} SHA256={hashlib.sha256(text.encode()).hexdigest()}', flush=True)
        return text, cached, lane, prompt
    def events(offset):
        with logfile.open('rb') as f:
            f.seek(offset)
            lines = [l.decode('ascii', errors='replace').split() for l in f if l.startswith(b'[fleet-cache-trace] ')]
        return [dict(x.split('=',1) for x in line[1:] if '=' in x) for line in lines]
    def hot_depth(offset, prompt):
        return max((int(e['depth']) for e in events(offset) if e.get('decision')=='insert' and int(e['depth'])<prompt), default=0)
    def decision(offset, what, **fields):
        return any(e.get('decision') == what and all(e.get(k)==str(v) for k,v in fields.items()) for e in events(offset))
    def phase(pool, incoming, word, expected_source, victim, incoming_depth=None):
        start = logfile.stat().st_size
        active = pool.submit(answer, a, 'Amber', True)
        deadline = time.monotonic()+30
        while not active.done() and time.monotonic()<deadline:
            if api('/health').get('decoding') == 1: break
            time.sleep(.02)
        else: raise Failure('did not observe live A decoding')
        boundary = logfile.stat().st_size
        arrival = pool.submit(answer, incoming, word)
        peak = 0
        while not arrival.done() and not active.done() and time.monotonic()<deadline:
            hh = api('/health'); peak = max(peak, hh.get('lanes_active',0)); time.sleep(.01)
        require(peak==2 and arrival.done() and not active.done(), 'no proof of simultaneous slots and early arrival completion')
        _, cached, lane, prompt = arrival.result()
        hh = api('/health')
        require(not active.done() and hh.get('decoding') == 1 and hh['inflight']==1, 'A not decoding after eviction')
        new = hot_depth(boundary,prompt)
        require(new > 512 and new != victim and (incoming_depth is None or new==incoming_depth), 'incoming endpoint depth ambiguous')
        for card in (0,1):
            require(decision(boundary,'evict_insert_bytes', victim_depth=victim, depth=new, card=card), f'no active-phase eviction on card {card}: {victim} -> {new}')
        if host: require(decision(boundary,'cold_spill',depth=victim), f'no host spill of {victim}')
        text, used, a_lane, _ = active.result()
        require(cached==0 and lane!=a_lane and text==reference and used==a_depth, 'cache/lane/text mismatch')
        if expected_source=='host': require(decision(start,'cold_restore',depth=a_depth),'A did not actually restore from host')
        else: require(decision(start,'lookup_hit',matched_depth=a_depth),'A did not actually restore from device')
        print(f'active A restored from {expected_source}; peak lanes=2; both cards evicted {victim} -> {new}; A still decoding after {word} ended',flush=True)
        return new
    start = logfile.stat().st_size
    reference, cached, _, prompt = answer(a,'Amber',True); a_depth = hot_depth(start,prompt)
    require(cached==0 and a_depth>512, 'control was not cold or inserted endpoint missing')
    with ThreadPoolExecutor(max_workers=2) as pool:
        b_depth = phase(pool,b,'Green','device',a_depth)
        if host:
            phase(pool,c,'Cyan','host',b_depth)  # this spill replaces the active A's host mapping
            offset=logfile.stat().st_size
            require(answer(b,'Green')[1]==b_depth and decision(offset,'cold_restore',depth=b_depth),'replacement host entry not reusable')
    # Without a host slot the first eviction removed A. With one, the second spill did.
    text,cached,_,_ = answer(a,'Amber',True)
    require(text==reference and cached==0,'released A survived unexpectedly or cold replay changed')
    h=api('/health'); require(h['inflight']==h['queued']==0 and h['lanes_active']==0,'server not idle')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--port',required=True,type=int); ap.add_argument('--log',required=True,type=Path); ap.add_argument('--host-slot',action='store_true'); a=ap.parse_args()
    if not 0<a.port<=65535 or a.port in (11434,11435): ap.error('choose a dedicated test port')
    run(a.port,a.log,a.host_slot); print('PASS')
