#!/usr/bin/env python3
"""Documents for ie-q27-hdump (separator: a line holding only 0x1e).
  make_docs.py chat <replies.jsonl> <out>      the served model's own replies, in its chat template
  make_docs.py files <out> <chars> <path>...   source / text files cut into pieces of about <chars> characters
"""
import json, os, sys
SEP = '\n\x1e\n'


def chat(src, out):
    n = 0
    with open(out, 'w') as fo:
        for line in open(src):
            j = json.loads(line)
            if j.get('error') or not (j.get('content') or j.get('tool_calls') or j.get('reasoning')): continue
            s = '<|im_start|>user\n' + j['prompt'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
            s += ((j.get('reasoning') or '').strip() + '\n' if j.get('reasoning') else '\n') + '</think>\n\n'
            s += (j.get('content') or '').strip()
            for tc in j.get('tool_calls') or []:
                f = tc['function']; args = f.get('arguments')
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except Exception: args = {}
                s += '\n\n<tool_call>\n<function=' + f['name'] + '>\n'
                for k, v in (args or {}).items():
                    s += '<parameter=' + k + '>\n' + (v if isinstance(v, str) else json.dumps(v)) + '\n</parameter>\n'
                s += '</function>\n</tool_call>'
            if j.get('n', 0) < 700: s += '<|im_end|>'
            fo.write(s + SEP); n += 1
    print(n, 'documents')


def files(out, chars, paths):
    n = 0
    with open(out, 'w') as fo:
        for root in paths:
            it = [root] if os.path.isfile(root) else [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in sorted(fs)]
            for p in it:
                if not p.endswith(('.cpp', '.hpp', '.py', '.md', '.sh', '.txt', '.json', '.ts', '.js', '.rs', '.go', '.c', '.h', '.html', '.css', '.yaml', '.toml')): continue
                try: t = open(p, encoding='utf-8').read()
                except Exception: continue
                if '\x1e' in t or len(t) < 400: continue
                for a in range(0, min(len(t), 6 * chars), chars):
                    piece = t[a:a + chars]
                    if len(piece) >= 400: fo.write(piece + SEP); n += 1
    print(n, 'documents')


if sys.argv[1] == 'chat': chat(sys.argv[2], sys.argv[3])
else: files(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
