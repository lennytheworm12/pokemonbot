"""Can the value function get past ~41% when it is trained on its own?

Trains only the win estimate (BCE on the final result) on self-play games of one fixed bot, and
scores it on games it hasn't seen. Splits are whole games, collected with separate seeds."""
import argparse, copy, glob, json, math, random, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from pokebot.imitation.dataset import Shard, batch_windows, select_trajectories, windows, stream_batches
from pokebot.imitation.train import load_policy, to_device

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--data', required=True); ap.add_argument('--arm', required=True)
ap.add_argument('--frac', type=float, default=1.0); ap.add_argument('--head-only', action='store_true'); ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--batch', type=int, default=128); ap.add_argument('--micro', type=int, default=32)
ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--eval-games', type=int, default=0); ap.add_argument('--device', default='cuda')
a = ap.parse_args(); W = 64; dev = torch.device(a.device); D = Path(a.data); torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
shards = lambda s: sorted(Path(p) for p in glob.glob(str(D / s / '*.npz')))
amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')

@torch.no_grad()
def predict(m, split):
    m.eval(); P, Y, Fr, G, S = [], [], [], [], []
    for p in shards(split):
        s = Shard.load(p); b = s.data['traj_start']; ids = s.data['traj_id']; n = len(b) - 1
        if a.eval_games: n = min(n, a.eval_games)
        w = []; tr = []
        for t in range(n):  # whole games, first 64 decisions (the span play handles in one window)
            w.append((int(b[t]), min(int(b[t + 1]), int(b[t]) + W))); tr.append(t)
        for i in range(0, n, 32):
            bt = to_device(batch_windows(s, w[i:i + 32], W), dev)
            with amp(): v = m(bt).value.float()
            v = v.cpu().numpy()
            for j, (lo, hi) in enumerate(w[i:i + 32]):
                L = hi - lo; T = int(b[tr[i + j] + 1] - b[tr[i + j]]); g = str(ids[tr[i + j]]).rsplit('_', 1)[0]
                P.append(v[j, :L]); Y.append(np.full(L, float(s.data['traj_won'][tr[i + j]]))); Fr.append(np.arange(L) / T); G.append(np.full(L, int(g.split("_")[-1]))); S.append(L)
    return tuple(np.concatenate(x) for x in (P, Y, Fr, G))

def metrics(logit, y, fr, g, temp=1.0, boot=True):
    p = 1 / (1 + np.exp(-logit / temp)); out = {}
    ev = lambda k: float(1 - ((p[k] - y[k]) ** 2).mean() / y[k].var())
    for n, lo, hi in (('all', 0, 1.01), ('early', 0, 1 / 3), ('mid', 1 / 3, 2 / 3), ('late', 2 / 3, 1.01)):
        k = (fr >= lo) & (fr < hi); out[n] = round(ev(k), 4)
    out['acc'] = round(float(((p > .5) == y).mean()), 4); out['bce'] = round(float(np.logaddexp(0, -np.where(y > 0, 1, -1) * logit / temp).mean()), 4)
    if boot:  # 95% range, resampling whole games
        _, inv = np.unique(g, return_inverse=True); K = inv.max() + 1
        agg = np.stack([np.bincount(inv, w, K) for w in ((p - y) ** 2, y, np.ones_like(y))], 1); r = np.random.default_rng(0); e = []
        for _ in range(400):
            s = agg[r.integers(0, K, K)].sum(0); q = s[1] / s[2]; e.append(1 - s[0] / s[2] / (q * (1 - q)))
        out['ci'] = [round(float(x), 4) for x in np.percentile(e, [2.5, 97.5])]; out['games'] = int(K)
    return out

def best_temp(l, y):
    return float(min(np.linspace(.5, 3, 51), key=lambda t: np.logaddexp(0, -np.where(y > 0, 1, -1) * l / t).mean()))

m, enc, _ = load_policy(a.ckpt, dev); hist = []; t0 = time.time()
def val(tag):
    l, y, fr, g = predict(m, 'val'); r = metrics(l, y, fr, g, boot=False); hist.append({'at': tag, **r}); print(f'{a.arm} val @ {tag}: {r}  {time.time() - t0:.0f}s', flush=True); return r['bce']
best, keep = val('start'), copy.deepcopy(m.state_dict())
if a.epochs:
    tr = shards('train'); tr = tr[:max(1, round(len(tr) * a.frac))]
    params = [p for n, p in m.named_parameters() if n.startswith('value_head') or not (a.head_only or 'critics' in n or '_head' in n)]
    for p in m.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    nw = sum(int(np.ceil(np.diff(np.load(p)['traj_start']) / W).sum()) for p in tr); total = a.max_steps or a.epochs * nw // a.batch
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=.01); warm = min(200, total // 10 + 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(s, total) / total))))
    print(f'{a.arm}: {len(tr)} shards, {nw} windows, {total} steps, {sum(p.numel() for p in params) / 1e6:.2f}M trained', flush=True)
    every = max(1, total // (a.epochs * 2)); run = 0.
    for step, (_, b) in enumerate(stream_batches(tr, a.batch, W, 0, None, loaders=2), 1):
        m.train(); nv = float(b['valid'].sum()); tot = 0.
        for i in range(0, a.batch, a.micro):
            tb = to_device({k: v[i:i + a.micro] for k, v in b.items()}, dev)
            with amp(): v = m(tb).value
            k = tb['valid']; loss = F.binary_cross_entropy_with_logits(v[k].float(), tb['won'].unsqueeze(1).expand_as(k)[k], reduction='sum') / nv
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); run = tot if step == 1 else .98 * run + .02 * tot
        if step % every == 0 or step == total:
            print(f'  step {step}/{total} train bce {run:.4f}', flush=True); x = val(step)
            if x < best: best, keep = x, copy.deepcopy(m.state_dict())
        if step >= total: break
    m.load_state_dict(keep)
l, y, fr, g = predict(m, 'val'); T = best_temp(l, y); res = {'arm': a.arm, 'temp': round(T, 2), 'history': hist}
for sp in ('test', 'test_unseen'):
    l, y, fr, g = predict(m, sp); res[sp] = metrics(l, y, fr, g); res[sp + '_calibrated'] = metrics(l, y, fr, g, T)
    np.savez_compressed(D / f'pred_{a.arm}_{sp}.npz', l=l, y=y, fr=fr)
(D / f'result_{a.arm}.json').write_text(json.dumps(res, indent=1)); print('RESULT', json.dumps({k: v for k, v in res.items() if k != 'history'}), flush=True)
if a.epochs: torch.save({'state_dict': keep, 'arm': a.arm}, D / f'value_{a.arm}.pt')
