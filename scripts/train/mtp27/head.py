#!/usr/bin/env python3
"""Qwen3.8-27B draft head (blk.64 + nextn) in PyTorch: offline acceptance measurement and fine-tuning.

Data = ie-q27-hdump output (<prefix>.hid fp16 [N, H], .tok int32 [N], .idx uint32 per document).
Position t of a document: token x_t in, hidden h_t out.  The engine's round from t: tn = x_{t+1} is already chosen;
draft step 0 reads (emb(x_{t+1}), h_t) and guesses x_{t+2}; step j >= 1 reads (emb(guess_{j-1}), the head's own output
of step j-1) and guesses x_{t+2+j}.

Two attention modes:
  burst : the engine today -- the head's KV holds only this burst's rows (step 0 attends to itself).
  ctx   : the head's KV holds step-0 K/V of every earlier position of the conversation (how the layer was trained).

  head.py labels <weights> <data>                    -> <data>.lab (the model's own top token at every position)
  head.py eval   <weights> <data> [--mode burst|ctx] [--ckpt F] [--steps 4]
  head.py train  <weights> <train_data> <val_data> --mode ctx --out F [--epochs 2] [--lr 2e-5]
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

H, HD, NQ, NKV, FF, ROPE_N, THETA, EPS = 5120, 256, 24, 4, 17408, 64, 1e7, 1e-6
DV = 65536                                   # the engine's draft vocabulary (the head's first rows)
MAT = ['nextn.eh_proj', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']
NRM = ['nextn.enorm', 'nextn.hnorm', 'nextn.shared_head_norm', 'attn_norm', 'post_attention_norm', 'attn_q_norm', 'attn_k_norm']


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    """x [..., T, heads, HD]; pos [T] (float). Halved pairs over the first ROPE_N dims."""
    half = ROPE_N // 2
    inv = torch.exp(-torch.arange(half, device=x.device, dtype=torch.float32) * 2.0 / ROPE_N * math.log(THETA))
    ang = pos.float()[:, None] * inv[None, :]                    # [T, half]
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    a, b, rest = x[..., :half], x[..., half:ROPE_N], x[..., ROPE_N:]
    return torch.cat([a * c - b * s, a * s + b * c, rest], -1)


class Head(torch.nn.Module):
    def __init__(self, wdir, dev):
        super().__init__()
        ld = lambda n: torch.from_numpy(np.load(os.path.join(wdir, n + '.npy')))
        self.p = torch.nn.ParameterDict()
        for n in MAT: self.p[n.replace('.', '_')] = torch.nn.Parameter(ld('blk.64.' + n + '.weight').float())
        for n in NRM: self.p[n.replace('.', '_')] = torch.nn.Parameter(ld('blk.64.' + n + '.weight').float())
        self.emb = ld('token_embd.weight').to(dev)                               # fp16, frozen
        self.lm = ld('output.weight')[:DV].float().to(dev)                       # frozen (the shared head's draft rows)
        self.to(dev)

    def w(self, n): return self.p[n.replace('.', '_')]

    def x_in(self, tok, hid):
        e = rms(self.emb[tok].float(), self.w('nextn.enorm'))
        h = rms(hid, self.w('nextn.hnorm'))
        return F.linear(torch.cat([e, h], -1), self.w('nextn.eh_proj'))

    def qkv(self, x, pos):
        xn = rms(x, self.w('attn_norm'))
        T = x.shape[0]
        qg = F.linear(xn, self.w('attn_q')).view(T, NQ, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:]
        k = F.linear(xn, self.w('attn_k')).view(T, NKV, HD)
        v = F.linear(xn, self.w('attn_v')).view(T, NKV, HD)
        q = rope(rms(q, self.w('attn_q_norm')), pos)
        k = rope(rms(k, self.w('attn_k_norm')), pos)
        return q, gate, k, v

    def finish(self, x, attn, gate):
        """attn [T, NQ, HD] -> the block's output row and the draft logits."""
        T = x.shape[0]
        x = x + F.linear((attn * torch.sigmoid(gate)).reshape(T, NQ * HD), self.w('attn_output'))
        xn = rms(x, self.w('post_attention_norm'))
        x = x + F.linear(F.silu(F.linear(xn, self.w('ffn_gate'))) * F.linear(xn, self.w('ffn_up')), self.w('ffn_down'))
        return x, F.linear(rms(x, self.w('nextn.shared_head_norm')), self.lm)

    def forward(self, tok, hid, steps, mode, window=0, drop=0):
        """One document. tok [L], hid [L, H]. Returns logits[j] [L - 1 - j... padded to T0, DV], T0 = L - 1 bases
        (base t uses h_t and x_{t+1}); step j at base t guesses x_{t+2+j} and is fed x_{t+1+j} (teacher forced)."""
        L = tok.shape[0]; T0 = L - 1
        dev = hid.device
        pos0 = torch.arange(T0, device=dev)
        g = NQ // NKV
        x = self.x_in(tok[1:], hid[:T0])                                 # step 0, base t = 0..T0-1
        q, gate, k, v = self.qkv(x, pos0 if mode == 'ctx' else torch.zeros_like(pos0))
        k0, v0 = k, v
        out = []
        bk, bv = [], []                                                  # this burst's rows of steps 1..j (per base)
        for j in range(steps):
            if j > 0:
                # base t, step j: token x_{t+1+j}; bases whose token runs off the document are padded with the last one
                idx = torch.clamp(pos0 + 1 + j, max=L - 1)
                x = self.x_in(tok[idx], x)
                q, gate, k, v = self.qkv(x, (pos0 + j) if mode == 'ctx' else torch.full_like(pos0, j))
                bk.append(k); bv.append(v)
            qh = q.view(T0, NKV, g, HD)                                  # query heads grouped by their KV head
            sc, vals = [], []
            if mode == 'ctx':
                s0 = torch.einsum('tkgd,skd->kgts', qh, k0) / math.sqrt(HD)       # [NKV, g, T0, T0]
                bad = torch.triu(torch.ones(T0, T0, dtype=torch.bool, device=dev), 1)
                if window: bad = bad | torch.tril(torch.ones(T0, T0, dtype=torch.bool, device=dev), -window)   # only the last `window` rows
                if drop: bad = bad | ((pos0[None, :] < drop) & (pos0[:, None] > pos0[None, :]))   # rows before `drop` missing (a restored state)
                s0 = s0.masked_fill(bad, float('-inf'))
                sc.append(s0)
            else:
                sc.append((torch.einsum('tkgd,tkd->kgt', qh, k0) / math.sqrt(HD))[..., None])   # the burst's row 0
            for i in range(len(bk)):
                sc.append((torch.einsum('tkgd,tkd->kgt', qh, bk[i]) / math.sqrt(HD))[..., None])
            p = torch.softmax(torch.cat(sc, -1), -1)
            if mode == 'ctx':
                a = torch.einsum('kgts,skd->tkgd', p[..., :T0], v0); o = T0
            else:
                a = p[..., 0].permute(2, 0, 1)[..., None] * v0[:, :, None, :]; o = 1
            for i in range(len(bv)):
                a = a + p[..., o + i].permute(2, 0, 1)[..., None] * bv[i][:, :, None, :]
            x, lg = self.finish(x, a.reshape(T0, NQ, HD), gate)
            out.append(lg)
        return out


class Data:
    def __init__(self, prefix):
        self.tok = np.fromfile(prefix + '.tok', dtype=np.int32)
        self.len = np.fromfile(prefix + '.idx', dtype=np.uint32).astype(np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.len)])
        self.hid = np.memmap(prefix + '.hid', dtype=np.float16, mode='r', shape=(len(self.tok), H))
        self.lab = np.fromfile(prefix + '.lab', dtype=np.int32) if os.path.exists(prefix + '.lab') else None
        assert self.off[-1] == len(self.tok)

    def doc(self, d, dev):
        a, b = self.off[d], self.off[d + 1]
        return (torch.from_numpy(self.tok[a:b].astype(np.int64)).to(dev), torch.from_numpy(np.ascontiguousarray(self.hid[a:b])).to(dev).float(),
                None if self.lab is None else torch.from_numpy(self.lab[a:b].astype(np.int64)).to(dev))


def labels(a, dev):
    d = Data(a.data)
    lm = torch.from_numpy(np.load(os.path.join(a.weights, 'output.weight.npy'))).to(dev)
    wn = torch.from_numpy(np.load(os.path.join(a.weights, 'output_norm.weight.npy'))).to(dev)
    out = np.zeros(len(d.tok), dtype=np.int32); same = 0; n = 0
    with torch.no_grad():
        for s in range(0, len(d.tok), 512):
            h = torch.from_numpy(np.ascontiguousarray(d.hid[s:s + 512])).to(dev).float()
            out[s:s + 512] = F.linear(rms(h, wn).half(), lm).float().argmax(-1).cpu().numpy()
    for i in range(len(d.len)):
        x = d.tok[d.off[i]:d.off[i + 1]]; y = out[d.off[i]:d.off[i + 1]]
        same += int((y[:-1] == x[1:]).sum()); n += len(x) - 1
    out.tofile(a.data + '.lab')
    print(f'labels: {len(out)} positions; the model\'s top token is the text\'s next token at {100.0 * same / n:.1f} %')


def targets(tok, lab, j, T0, use_lab):
    """Step j at base t guesses position t+2+j's token = the choice made from h_{t+1+j}: the text's token there, or the
    model's own top token (lab[t+1+j]). Returns (target [T0], valid [T0])."""
    L = tok.shape[0]
    t = torch.arange(T0, device=tok.device)
    if use_lab:
        ok = t + 1 + j <= L - 1
        tg = lab[torch.clamp(t + 1 + j, max=L - 1)]
    else:
        ok = t + 2 + j <= L - 1
        tg = tok[torch.clamp(t + 2 + j, max=L - 1)]
    return tg, ok


def evaluate(m, d, docs, steps, mode, dev, skip=40, use_lab=False, window=0):
    hit = np.zeros(steps); alive = np.zeros(steps); rounds = 0; toks = np.zeros(steps + 1)
    m.eval()
    with torch.no_grad():
        for i in docs:
            tok, hid, lab = d.doc(i, dev)
            if tok.shape[0] < skip + steps + 4: continue
            lg = m(tok, hid, steps, mode, window)
            T0 = tok.shape[0] - 1
            run = torch.ones(T0, dtype=torch.bool, device=dev); run[:skip] = False
            for j in range(steps):
                tg, ok = targets(tok, lab, j, T0, use_lab)
                run = run & ok
                if j == 0: rounds += int(run.sum()); toks[0] += int(run.sum())
                alive[j] += int(run.sum())
                run = run & (lg[j].argmax(-1) == tg)
                hit[j] += int(run.sum()); toks[j + 1] += int(run.sum())
    acc = hit / np.maximum(alive, 1)
    tpr = np.cumsum(toks) / max(rounds, 1)                       # tokens a round with 1 + j drafts checked
    return acc, tpr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('weights'); ap.add_argument('data'); ap.add_argument('val', nargs='?')
    ap.add_argument('--mode', default='burst'); ap.add_argument('--ckpt'); ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--out'); ap.add_argument('--epochs', type=float, default=2); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--dev', default='xpu'); ap.add_argument('--max-docs', type=int, default=0); ap.add_argument('--lab', type=int, default=0)
    ap.add_argument('--max-len', type=int, default=768); ap.add_argument('--window', type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.dev)
    if a.cmd == 'labels': return labels(a, dev)
    m = Head(a.weights, dev)
    if a.ckpt: m.p.load_state_dict(torch.load(a.ckpt, map_location=dev))
    if a.cmd == 'eval':
        d = Data(a.data); n = len(d.len) if not a.max_docs else min(a.max_docs, len(d.len))
        t0 = time.time()
        acc, tpr = evaluate(m, d, range(n), a.steps, a.mode, dev, use_lab=bool(a.lab), window=a.window)
        print(f'eval {a.mode} w{a.window} ({n} docs, {time.time() - t0:.0f} s, target = {"model top token" if a.lab else "text token"}): step accuracy given the steps before ' +
              ' '.join(f'{100 * x:.1f}' for x in acc) + f' %; tokens a round with 1..{a.steps} drafts: ' + ' '.join(f'{x:.3f}' for x in tpr[1:]))
        return
    if a.cmd == 'train':
        d = Data(a.data); dv = Data(a.val)
        assert d.lab is not None, 'run labels first'
        opt = torch.optim.AdamW(m.p.parameters(), lr=a.lr, weight_decay=0.0)
        nd = len(d.len); total = int(a.epochs * nd); rng = np.random.default_rng(0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
        wj = [1.0, 0.8, 0.5, 0.3][:a.steps]
        vdocs = range(min(60, len(dv.len)))
        acc, tpr = evaluate(m, dv, vdocs, a.steps, a.mode, dev, use_lab=True, window=a.window)
        print('start: acc ' + ' '.join(f'{100 * x:.1f}' for x in acc) + ' tokens/round ' + ' '.join(f'{x:.3f}' for x in tpr[1:]), flush=True)
        t0 = time.time(); run = 0.0
        for it in range(total):
            i = int(rng.integers(nd))
            tok, hid, lab = d.doc(i, dev)
            if tok.shape[0] > a.max_len:
                s = int(rng.integers(tok.shape[0] - a.max_len + 1)) if a.mode == 'burst' else 0
                tok, hid, lab = tok[s:s + a.max_len], hid[s:s + a.max_len], lab[s:s + a.max_len]
            if tok.shape[0] < 16: sched.step(); continue
            m.train()
            lg = m(tok, hid, a.steps, a.mode, a.window, int(rng.integers(tok.shape[0] // 2)) if a.window and rng.random() < 0.3 else 0)
            T0 = tok.shape[0] - 1; loss = 0.0
            for j in range(a.steps):
                tg, ok = targets(tok, lab, j, T0, True)
                ok = ok & (tg < DV)
                if ok.any(): loss = loss + wj[j] * F.cross_entropy(lg[j][ok], tg[ok])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.p.parameters(), 1.0)
            opt.step(); sched.step()
            run = 0.98 * run + 0.02 * float(loss) if it else float(loss)
            if (it + 1) % 100 == 0: print(f'it {it + 1}/{total} loss {run:.4f} {(time.time() - t0) / (it + 1):.2f} s/it', flush=True)
            if (it + 1) % 1000 == 0 or it + 1 == total:
                acc, tpr = evaluate(m, dv, vdocs, a.steps, a.mode, dev, use_lab=True, window=a.window)
                print(f'val at {it + 1}: acc ' + ' '.join(f'{100 * x:.1f}' for x in acc) + ' tokens/round ' + ' '.join(f'{x:.3f}' for x in tpr[1:]), flush=True)
                torch.save(m.p.state_dict(), a.out)


if __name__ == '__main__':
    main()
