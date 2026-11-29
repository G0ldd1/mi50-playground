#!/usr/bin/env python3
# kld.py REF.f32 TEST.f32 N_VOCAB [TOKENS_FILE] : per-position KL(ref || test) of two maya IK2_LOGITS_OUT dumps
# (raw logits, [n][n_vocab] f32) over the same forced tokens; prints mean / median / p99 / max KLD, top-1 agreement,
# and, with the forced token ids, both runs' perplexity of the actual next tokens.
import sys, numpy as np
ref = np.fromfile(sys.argv[1], dtype=np.float32)
tst = np.fromfile(sys.argv[2], dtype=np.float32)
V = int(sys.argv[3])
n = min(ref.size, tst.size) // V
ref = ref[:n * V].reshape(n, V).astype(np.float64)
tst = tst[:n * V].reshape(n, V).astype(np.float64)
def logsm(x):
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
lr, lt = logsm(ref), logsm(tst)
kl = (np.exp(lr) * (lr - lt)).sum(1)
top = (ref.argmax(1) == tst.argmax(1)).mean()
print(f"positions {n}  KLD mean {kl.mean():.6f}  median {np.median(kl):.6f}  p99 {np.percentile(kl, 99):.6f}  "
      f"max {kl.max():.6f}  same-top1 {100 * top:.2f}%")
if len(sys.argv) > 4:
    ids = [int(t) for t in open(sys.argv[4]).read().replace("\n", "").split(",") if t.strip()]
    # logits row i follows fed token i and predicts token i+1
    m = min(n - 1, len(ids) - 1)
    nx = np.array(ids[1:m + 1])
    pr = np.exp(-lr[np.arange(m), nx].mean())
    pt = np.exp(-lt[np.arange(m), nx].mean())
    print(f"PPL ref {pr:.4f}  test {pt:.4f}  (ratio {pt / pr:.5f})")
