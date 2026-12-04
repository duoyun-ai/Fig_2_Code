#!/usr/bin/env python3
"""
t15_prior_contribution.py

How much of the raw phoneme error does the language prior remove, session by
session, in participant T15's public online Copy Task data?

Data:   t15_copyTask.pkl from Card et al. (2024), Dryad doi:10.5061/dryad.dncjsxm85
Fields used (as in the official repo's analyses/figure_2.ipynb):
    cue_sentence, cue_sentence_phonemes, decoded_phonemes_raw,
    decoded_sentence, decoded_sentence_phonemes, post_implant_day, vocab_size

Per session (post-implant day x vocabulary size), all in the same phoneme space:
    PER_raw   = edit(cue phonemes, RNN phonemes before the prior) / n cue phonemes
    PER_LM    = edit(cue phonemes, phonemes of the decoded words) / n cue phonemes
    Delta     = PER_raw - PER_LM                      (absolute correction)
    RelCorr   = Delta / PER_raw                       (share of raw phoneme errors removed)
WER is also computed so you can check the numbers against Card et al. (2024), Fig. 2.

Usage:
    pip install numpy scipy matplotlib
    python t15_prior_contribution.py path/to/t15_copyTask.pkl [--no-sil] [--out results]
"""

import argparse
import io
import os
import pickle
import sys

import numpy as np

# 1. Safe loading. A pickle can run code when loaded, so only numpy and basic
#    Python containers are allowed. Use --trust only if you accept the file.

_ALLOWED = {
    ("builtins", n) for n in
    ("list", "dict", "set", "frozenset", "tuple", "str", "int", "float",
     "complex", "bool", "bytes", "bytearray")
} | {("collections", "OrderedDict"), ("collections", "defaultdict")}
_NUMPY_OK = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module.startswith("numpy") and (name in _NUMPY_OK or module == "numpy.dtypes"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Blocked object '{module}.{name}'. Inspect the file; rerun with --trust "
            f"only if you are sure it is the official Dryad file.")


def load_pkl(path, trust=False):
    with open(path, "rb") as f:
        raw = f.read()
    if trust:
        return pickle.loads(raw)
    return SafeUnpickler(io.BytesIO(raw)).load()


# 2. Edit distance (plain Python ints, so no uint8 overflow on long sentences)

def edit_distance(r, h):
    r, h = list(r), list(h)
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, cur[j - 1] + 1, prev[j] + 1)
        prev = cur
    return prev[-1]


def strip_sil(seq):
    return [p for p in seq if p != "SIL"]


# 3. Per-trial error counts

def trial_table(dat, keep_sil=True):
    n = len(dat["cue_sentence"])
    rows = []
    for i in range(n):
        ref = list(dat["cue_sentence_phonemes"][i])
        raw = list(dat["decoded_phonemes_raw"][i])
        lm = list(dat["decoded_sentence_phonemes"][i])
        if not keep_sil:
            ref, raw, lm = strip_sil(ref), strip_sil(raw), strip_sil(lm)
        ref_w = str(dat["cue_sentence"][i]).split()
        hyp_w = str(dat["decoded_sentence"][i]).split()
        rows.append(dict(
            day=int(np.asarray(dat["post_implant_day"])[i]),
            vocab=int(np.asarray(dat["vocab_size"])[i]),
            n_ph=len(ref),
            e_raw=edit_distance(ref, raw),
            e_lm=edit_distance(ref, lm),
            n_w=len(ref_w),
            e_w=edit_distance(ref_w, hyp_w),
        ))
    return rows


# 4. Per-session aggregates with paired trial bootstrap (10,000 resamples)

def session_stats(rows, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for vocab in sorted({r["vocab"] for r in rows}):
        for day in sorted({r["day"] for r in rows if r["vocab"] == vocab}):
            t = [r for r in rows if r["vocab"] == vocab and r["day"] == day]
            n_ph = np.array([r["n_ph"] for r in t], float)
            e_raw = np.array([r["e_raw"] for r in t], float)
            e_lm = np.array([r["e_lm"] for r in t], float)
            n_w = np.array([r["n_w"] for r in t], float)
            e_w = np.array([r["e_w"] for r in t], float)

            per_raw = e_raw.sum() / n_ph.sum()
            per_lm = e_lm.sum() / n_ph.sum()
            rel = (e_raw.sum() - e_lm.sum()) / e_raw.sum() if e_raw.sum() > 0 else np.nan

            idx = rng.integers(0, len(t), size=(n_boot, len(t)))  # resample trials, paired
            b_raw = e_raw[idx].sum(1) / n_ph[idx].sum(1)
            b_lm = e_lm[idx].sum(1) / n_ph[idx].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b_rel = (e_raw[idx].sum(1) - e_lm[idx].sum(1)) / e_raw[idx].sum(1)
            ci = lambda x: np.nanpercentile(x, [2.5, 97.5])

            out.append(dict(
                vocab=vocab, day=day, n_trials=len(t),
                PER_raw=per_raw, PER_raw_lo=ci(b_raw)[0], PER_raw_hi=ci(b_raw)[1],
                PER_LM=per_lm, PER_LM_lo=ci(b_lm)[0], PER_LM_hi=ci(b_lm)[1],
                Delta=per_raw - per_lm,
                RelCorr=rel, RelCorr_lo=ci(b_rel)[0], RelCorr_hi=ci(b_rel)[1],
                WER=e_w.sum() / n_w.sum(),
            ))
    return out


# 5. Trend across sessions: Spearman rho with permutation p-value
def spearman_perm(x, y, n_perm=10000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return np.nan, np.nan, len(x)
    rank = lambda v: np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort").astype(float)
    try:
        from scipy.stats import rankdata
        rank = rankdata  # handles ties properly
    except ImportError:
        pass
    rx, ry = rank(x), rank(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)
    return rho, p, len(x)


def trend_word(rho, p, alpha=0.05):
    if np.isnan(rho):
        return "too few sessions to test"
    if p >= alpha:
        return "stable (no monotonic trend)"
    return "declining" if rho < 0 else "increasing"


# 6. Figure

def make_figure(stats, vocab, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [r for r in stats if r["vocab"] == vocab]
    d = np.array([r["day"] for r in s])
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for key, lab, mk in (("PER_raw", r"PER$_{raw}$ (before prior)", "o"),
                         ("PER_LM", r"PER$_{LM}$ (after prior)", "s")):
        y = np.array([r[key] for r in s]) * 100
        lo = np.array([r[key + "_lo"] for r in s]) * 100
        hi = np.array([r[key + "_hi"] for r in s]) * 100
        ax.errorbar(d, y, yerr=[y - lo, hi - y], fmt=mk + "-", ms=3, lw=0.8,
                    capsize=1.5, label=lab)
    ax.set_xlabel("Post-implant day")
    ax.set_ylabel("Phoneme error rate (%)")
    ax2 = ax.twinx()
    ax2.plot(d, np.array([r["RelCorr"] for r in s]) * 100, "k:", lw=1,
             label="Share of raw errors removed")
    ax2.set_ylabel("Removed by prior (%)")
    ax2.set_ylim(0, 100)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, frameon=False, loc="upper right")
    for a in (ax, ax2):
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    fig.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=300)
    plt.close(fig)


# 7. Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--no-sil", action="store_true",
                    help="drop word-boundary SIL tokens (sensitivity analysis)")
    ap.add_argument("--trust", action="store_true", help="load pickle without the safety filter")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    dat = load_pkl(args.pkl, trust=args.trust)
    print("Keys in file:", sorted(dat.keys()))
    os.makedirs(args.out, exist_ok=True)

    rows = trial_table(dat, keep_sil=not args.no_sil)
    stats = session_stats(rows)

    # per-session table
    cols = ["vocab", "day", "n_trials", "PER_raw", "PER_raw_lo", "PER_raw_hi",
            "PER_LM", "PER_LM_lo", "PER_LM_hi", "Delta", "RelCorr",
            "RelCorr_lo", "RelCorr_hi", "WER"]
    tag = "_nosil" if args.no_sil else ""
    with open(os.path.join(args.out, f"per_session{tag}.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in stats:
            f.write(",".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

    print("\nSanity check: compare PER_raw and WER with Card et al. (2024) Fig. 2")
    print(f"{'vocab':>7} {'day':>5} {'n':>4} {'PER_raw%':>9} {'PER_LM%':>8} {'removed%':>9} {'WER%':>6}")
    for r in stats:
        print(f"{r['vocab']:>7} {r['day']:>5} {r['n_trials']:>4} {100*r['PER_raw']:9.2f} "
              f"{100*r['PER_LM']:8.2f} {100*r['RelCorr']:9.1f} {100*r['WER']:6.2f}")

    # abstract numbers, reported separately for each vocabulary
    lines = []
    for vocab in sorted({r["vocab"] for r in stats}):
        s = [r for r in stats if r["vocab"] == vocab]
        rel = np.array([r["RelCorr"] for r in s])
        days = np.array([r["day"] for r in s])
        tot_raw = sum(x["e_raw"] for x in rows if x["vocab"] == vocab)
        tot_lm = sum(x["e_lm"] for x in rows if x["vocab"] == vocab)
        pooled = (tot_raw - tot_lm) / tot_raw if tot_raw else np.nan
        rho, p, n = spearman_perm(days, rel)
        rho_raw, p_raw, _ = spearman_perm(days, [r["PER_raw"] for r in s])
        lines += [
            f"\n=== Vocabulary {vocab:,} words ===",
            f"N sessions = {len(s)}, days {days.min()}-{days.max()} "
            f"(span {days.max() - days.min()} days), trials = {sum(r['n_trials'] for r in s)}",
            f"[X] median share of raw phoneme errors removed by the prior = {100*np.nanmedian(rel):.1f}%",
            f"    pooled over all trials = {100*pooled:.1f}%",
            f"[a-b] range across sessions = {100*np.nanmin(rel):.1f}%-{100*np.nanmax(rel):.1f}%",
            f"Trend of share removed vs day: Spearman rho = {rho:.2f}, permutation p = {p:.3g} "
            f"-> {trend_word(rho, p)}",
            f"Trend of PER_raw vs day:       Spearman rho = {rho_raw:.2f}, permutation p = {p_raw:.3g} "
            f"-> {trend_word(rho_raw, p_raw)}",
        ]
        if len(s) >= 2:
            make_figure(stats, vocab, os.path.join(args.out, f"fig2_vocab{vocab}{tag}"))
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(args.out, f"summary{tag}.txt"), "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved: {args.out}/per_session{tag}.csv, summary{tag}.txt, fig2_*.pdf/png")


if __name__ == "__main__":
    main()
