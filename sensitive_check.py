"""Sensitivity checks reported in Results IV-D (125,000-word vocabulary)."""
import sys, io, pickle, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from t15_prior_contribution import load_pkl, trial_table, spearman_perm
dat = load_pkl(sys.argv[1])
rows = [r for r in trial_table(dat) if r["vocab"] == 125000]
dur = np.asarray(dat["speech_duration_s"]); voc = np.asarray(dat["vocab_size"])
days = sorted({r["day"] for r in rows})
D, S, PR, NPH, ABS = [], [], [], [], []
for d in days:
    t = [r for r in rows if r["day"] == d]
    n = sum(r["n_ph"] for r in t); er = sum(r["e_raw"] for r in t); el = sum(r["e_lm"] for r in t)
    D.append(d); PR.append(er/n); S.append((er-el)/er); ABS.append((er-el)/n); NPH.append(n/len(t))
print("day  mean_phonemes_per_sentence  abs_delta%")
for d, m, a in zip(D, NPH, ABS): print(f"{d:4d}  {m:6.1f}  {100*a:6.2f}")
for name, y in [("abs Delta vs day", ABS), ("sentence length vs day", NPH), ("share removed vs PER_raw", None)]:
    if y is None:
        rho, p, n = spearman_perm(PR, S)
    else:
        rho, p, n = spearman_perm(D, y)
    print(f"{name}: rho={rho:.2f}, p={p:.3g}, n={n}")
early = [s for d, s in zip(D, S) if d <= 95]; late = [s for d, s in zip(D, S) if d > 95]
rho, p, n = spearman_perm([d for d in D if d <= 95], early)
print(f"share vs day, days <=95 only: rho={rho:.2f}, p={p:.3g}, n={n}; late sessions share={[round(100*x,1) for x in late]}")