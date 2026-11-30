#!/usr/bin/env python3
"""Host-only contract tests. No listener, GPU, model, or network access."""
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from io import BufferedReader, BytesIO, StringIO
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import serve_lane_regression as gate


class Fixture:
    """Release the concurrent calls only once the health reader sees both."""
    def __init__(self, mutation=None):
        self.mutation = mutation
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.active = 0
        self.calls = Counter()
        self.payloads = {}

    def __call__(self, path, body=None):
        if path == '/health':
            with self.lock:
                n = self.active
            if n == 2:
                self.release.set()
            h = {'status': 'ok', 'parallel': 2, 'queued': 0, 'inflight': n, 'decoding': min(1, n)}
            if self.mutation not in ('ids only', 'admission only'):
                h['lanes_active'] = min(1, n) if self.mutation == 'serialized' else n
            return h
        if path == '/v1/models':
            return {'data': [{'id': 'fixture'}]}
        assert path == '/v1/chat/completions'
        assert body['temperature'] == 0 and body['enable_thinking'] is False
        system = body['messages'][0]['content']
        answer = system.split('The exact answer is: ', 1)[1].split('\n', 1)[0]
        first = answer == gate.ANSWERS[0]
        with self.lock:
            wire = json.dumps(body, sort_keys=True)
            prev = self.payloads.setdefault(answer, wire)
            if first:
                assert wire == prev, 'A changed between phases'
            if answer == gate.ANSWERS[1] and self.calls[answer]:
                assert wire != prev, 'B was primed with its exact pair payload'
            self.calls[answer] += 1
            i = self.calls[answer]
            self.active += 1
        if i == 2 and self.mutation != 'early A' and not self.release.wait(3):
            raise AssertionError('pair did not overlap')
        with self.lock:
            self.active -= 1
        cache = 0 if i == 1 or not first else 128
        if not first and i == 2 and self.mutation == 'hot B':
            cache = 174
        if i == 3 and self.mutation in ('no reuse', 'header only'):
            cache = 0 if self.mutation == 'no reuse' else 3
        lane = 1 if first or self.mutation == 'same lane' else 2
        if self.mutation == 'swap' and i == 2:
            answer = gate.ANSWERS[1 if first else 0]
        if self.mutation == 'repeat corruption' and i == 3:
            answer += ' '
        if self.mutation == 'bad solo' and i == 1:
            answer = 'garbage'
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': answer}}],
                'usage': {'prompt_tokens': 175, 'prompt_tokens_details': {'cached_tokens': cache},
                          'ie': {} if self.mutation in ('counts only', 'admission only') else {'lane': lane}}}


class StopFixture:
    """Two physical slots. Hold independent and replacement until sampled together."""
    def __init__(self, fault=None):
        self.fault = fault
        self.active = set()
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.closed = False
        self.replacement = None

    @contextmanager
    def stream(self, body):
        assert body['stream'] is True
        self.active.add('Draft')
        try:
            yield BytesIO(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                          b'data: {"choices":[{"delta":{"content":"Several words at once"}}]}\n\n')
        finally:
            with self.lock:
                self.closed = True
                if self.fault != 'stuck':
                    self.active.remove('Draft')

    def __call__(self, path, body=None):
        if path == '/v1/models':
            return {'data': [{'id': 'fake'}]}
        if path == '/health':
            with self.lock:
                n = len(self.active)
                if self.active == {'Independent', 'Replacement'}:
                    self.release.set()
            return dict(status='ok', parallel=2, queued=0, inflight=n, decoding=n,
                        lanes_active=min(n, 1) if self.fault == 'serialized' else n)
        assert path == '/v1/chat/completions' and not body['stream']
        tag = body['messages'][0]['content'].split()[0]
        assert tag in ('Independent', 'Replacement')
        independent = tag == 'Independent'
        repeat = not independent and self.replacement is not None
        if not independent:
            assert self.closed
            if repeat:
                assert self.replacement == body
            self.replacement = body
        if not repeat:
            with self.lock:
                self.active.add(tag)
            # Finite stand-in for a request finishing even if no overlap.
            self.release.wait(0.5)
            with self.lock:
                self.active.remove(tag)
        text = gate.ANSWERS[0 if independent else 1]
        if self.fault == tag or (self.fault == 'bad replay' and repeat):
            text = 'wrong reply'
        cached = 160 if repeat or self.fault == 'not cold' else 0
        if self.fault == 'no hit':
            cached = 1
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': text}}],
                'usage': {'prompt_tokens': 180, 'prompt_tokens_details': {'cached_tokens': cached}}}


class StopTest(unittest.TestCase):
    def test_stop_replace(self):
        fx = StopFixture()
        with redirect_stdout(StringIO()):
            gate.run(fx, stream=fx.stream, timeout=0.4)
        self.assertTrue(fx.closed)
        self.assertFalse(fx.active)

    def test_reject_missing_evidence(self):
        for fault in ('serialized', 'stuck', 'Independent', 'Replacement', 'bad replay', 'no hit', 'not cold'):
            fx = StopFixture(fault)
            with self.subTest(fault=fault), redirect_stdout(StringIO()), self.assertRaises(gate.Failure):
                gate.run(fx, stream=fx.stream, timeout=0.2)
            self.assertTrue(fx.closed)

    def test_incremental_http_close_without_draining_response(self):
        # Real HTTPResponse decoder on in-memory chunked bytes. The SSE line
        # straddles HTTP chunks; the stream has no terminating zero chunk.
        data = b'data: {"choices":[{"delta":{"content":"one whole phrase"}}]}\n\n'
        chunks = b''.join(b'%x\r\n' % len(c) + c + b'\r\n' for c in (data[:12], data[12:]))
        wire = BytesIO(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n'
                       b'Transfer-Encoding: chunked\r\n\r\n' + chunks)
        class Socket:
            def makefile(self, mode):
                return BufferedReader(wire)
        response = gate.http.client.HTTPResponse(Socket())
        response.begin()
        with patch.object(gate.http.client, 'HTTPConnection') as connect:
            conn = connect.return_value
            conn.getresponse.return_value = response
            with gate.streaming(11436, {'stream': True}) as r:
                self.assertEqual(gate.first_content(r, time.monotonic() + 1), 'one whole phrase')
            self.assertTrue(wire.closed)
            conn.close.assert_called_once_with()
            connect.assert_called_once_with('127.0.0.1', 11436, timeout=90)

    def test_no_stop_on_finished_or_empty_stream(self):
        for ending in (b'', b'data: [DONE]\n', b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n'):
            with self.subTest(ending=ending), self.assertRaises(gate.Failure):
                gate.first_content(BytesIO(ending), time.monotonic() + 1)


class GateTest(unittest.TestCase):
    def test_complete_sequence(self):
        for telemetry in (None, 'ids only', 'counts only'):
            fx = Fixture(telemetry)
            with self.subTest(telemetry=telemetry), redirect_stdout(StringIO()):
                gate.run(fx, stagger=0)
                self.assertEqual(list(fx.calls.values()), [3, 2] + [1] * 6)

    def test_false_positives_rejected(self):
        for mutation in ('bad solo', 'swap', 'serialized', 'same lane', 'admission only',
                         'no reuse', 'header only', 'repeat corruption', 'early A', 'hot B'):
            with self.subTest(mutation=mutation), redirect_stdout(StringIO()), self.assertRaises(gate.Failure):
                gate.run(Fixture(mutation), stagger=0)


if __name__ == '__main__':
    unittest.main()
