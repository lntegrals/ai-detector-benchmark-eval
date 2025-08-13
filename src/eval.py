# src/eval.py  — leakage-safe + extra signals + thresholds
from __future__ import annotations
from pathlib import Path
import math, re
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_fscore_support, accuracy_score, auc as sk_auc

# existing project helpers
from detectors.perplexity import ppl
from detectors.stylometry import feats
from detectors.embeddings import ai_score

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "data.csv"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(exist_ok=True)
EPS = 1e-9
np.random.seed(42)

REQUIRED_COLS = ["id","text","label","domain","paraphrase_level","language","source","notes"]

def require_columns(df: pd.DataFrame, cols: List[str]) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns: {miss}")

def to_binary_label(x: str) -> int:
    x = str(x).strip().lower()
    if x in ("ai","llm","model"): return 1
    if x in ("human","hum","person"): return 0
    raise ValueError(f"Bad label '{x}' (use 'ai' or 'human').")

def percent_rank(s: pd.Series) -> pd.Series:
    if len(s) <= 1: return pd.Series([0.5]*len(s), index=s.index)
    return s.rank(pct=True, method="average").astype(float)

# ---------- cheap extra signals ----------
_word_re = re.compile(r"[A-Za-z']+")

def _sentences(text: str) -> list[str]:
    # simple sentence split on . ! ?
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]

def _tokens(text: str) -> list[str]:
    return _word_re.findall(text.lower())

def burst_cv(text: str) -> float:
    """Coefficient of variation over sentence lengths (std/mean)."""
    sents = _sentences(text)
    if len(sents) < 2: return 0.0
    lengths = np.array([len(_tokens(s)) for s in sents], dtype=float)
    m = lengths.mean()
    sd = lengths.std(ddof=0)
    return float(sd / (m + EPS))

def word_entropy(text: str) -> float:
    """Shannon entropy over word types (bits)."""
    toks = _tokens(text)
    if not toks: return 0.0
    vals, counts = np.unique(toks, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p + EPS)).sum())

# ---------- leakage-safe embedding score ----------
def emb_score_loocv(text: str, is_ai: bool, ai_all: List[str]) -> float:
    if not ai_all: return 0.0
    if is_ai:
        prot = [t for t in ai_all if t != text]
        if not prot: prot = ai_all[:]  # edge case: only one AI text
    else:
        prot = ai_all
    return float(ai_score(text, prot))

def safe_auc(y_true: pd.Series, y_score: pd.Series) -> float:
    y = pd.Series(y_true).astype(int)
    if y.nunique() < 2: return float("nan")
    try: return float(roc_auc_score(y, y_score))
    except Exception: return float("nan")

def slice_auc(df: pd.DataFrame, by_col: str, score_col: str) -> list[tuple[str,float,int]]:
    out = []
    for v, sub in df.groupby(by_col):
        out.append((str(v), safe_auc(sub["label_bin"], sub[score_col]), len(sub)))
    return out

# ---------- threshold utilities ----------
def metrics_at_threshold(y: np.ndarray, scores: np.ndarray, t: float) -> dict:
    pred = (scores >= t).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    acc = accuracy_score(y, pred)
    # compute TPR/FPR
    tp = np.sum((y==1) & (pred==1))
    fp = np.sum((y==0) & (pred==1))
    fn = np.sum((y==1) & (pred==0))
    tn = np.sum((y==0) & (pred==0))
    tpr = tp / (tp + fn + EPS)
    fpr = fp / (fp + tn + EPS)
    return {"threshold": float(t), "precision": float(prec), "recall": float(rec),
            "f1": float(f1), "accuracy": float(acc), "tpr": float(tpr), "fpr": float(fpr)}

def best_thresholds(y: np.ndarray, scores: np.ndarray) -> tuple[dict, dict]:
    # Youden's J from ROC curve (J = TPR - FPR)
    fpr, tpr, thr = roc_curve(y, scores)
    j = tpr - fpr
    j_idx = int(np.nanargmax(j))
    bestJ = metrics_at_threshold(y, scores, thr[j_idx])
    # best F1: scan unique score thresholds
    uniq = np.unique(scores)
    f1_best, bestF1 = -1.0, None
    for t in uniq:
        m = metrics_at_threshold(y, scores, t)
        if m["f1"] > f1_best:
            f1_best, bestF1 = m["f1"], m
    return bestJ, bestF1

def main():
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing {DATA_CSV}")
    DF = pd.read_csv(DATA_CSV)
    require_columns(DF, REQUIRED_COLS)
    DF["label_bin"] = DF["label"].apply(to_binary_label).astype(int)

    ai_all = DF.loc[DF["label_bin"]==1, "text"].astype(str).tolist()

    rows = []
    for _, r in DF.iterrows():
        text = str(r["text"])
        # perplexity -> invert so higher means "more AI-like"
        try:
            px = float(ppl(text))
        except Exception:
            px = float("inf")
        ppl_inv = 1.0 / (px + EPS)

        # stylometry (existing)
        try:
            s_avg_len, s_stop, s_punct, s_ttr = feats(text)
        except Exception:
            s_avg_len, s_stop, s_punct, s_ttr = (float("nan"),)*4

        # embeddings (leave-one-out)
        em = emb_score_loocv(text, bool(r["label_bin"]==1), ai_all)
        # extra signals
        bcv = burst_cv(text)
        went = word_entropy(text)

        rows.append({
            "id": r["id"], "label": r["label"], "label_bin": int(r["label_bin"]),
            "text_len": len(text),
            "domain": r["domain"], "paraphrase_level": r["paraphrase_level"],
            "language": r["language"], "source": r["source"], "notes": r["notes"],
            "ppl_inv": ppl_inv, "emb": em,
            "avg_sent_len": s_avg_len, "stop_rate": s_stop, "punct_rate": s_punct, "ttr": s_ttr,
            "burst_cv": bcv, "word_entropy": went
        })

    S = pd.DataFrame(rows)

    # percentile-normalize
    S["ppl_inv_pr"] = percent_rank(S["ppl_inv"])
    S["emb_pr"]     = percent_rank(S["emb"])
    S["burst_pr"]   = percent_rank(S["burst_cv"])
    S["lexent_pr"]  = percent_rank(S["word_entropy"])

    # weighted combo (lean on strong emb, keep others contributing)
    S["combo"] = (0.50*S["emb_pr"] +
                  0.25*S["ppl_inv_pr"] +
                  0.15*S["burst_pr"] +
                  0.10*S["lexent_pr"])

    # metrics
    auc_overall = safe_auc(S["label_bin"], S["combo"])
    auc_ppl     = safe_auc(S["label_bin"], S["ppl_inv"])
    auc_emb     = safe_auc(S["label_bin"], S["emb"])

    slices = {
        "paraphrase_level": slice_auc(S, "paraphrase_level", "combo"),
        "language":         slice_auc(S, "language", "combo"),
        "domain":           slice_auc(S, "domain", "combo"),
    }

    # thresholds
    y = S["label_bin"].to_numpy().astype(int)
    bestJ, bestF1 = (None, None)
    if np.unique(y).size == 2:
        bestJ, bestF1 = best_thresholds(y, S["combo"].to_numpy())

    # save artifacts
    RES_DIR.mkdir(exist_ok=True)
    S.to_csv(RES_DIR / "metrics.csv", index=False)

    with open(RES_DIR / "summary.txt","w",encoding="utf-8") as f:
        f.write(f"Overall AUC (combo): {auc_overall:.3f}\n")
        f.write(f"AUC (ppl_inv): {auc_ppl:.3f}\n")
        f.write(f"AUC (emb): {auc_emb:.3f}\n")

        f.write("\nLabel counts:\n")
        for v, n in S["label"].value_counts().items():
            f.write(f"  {v:>6}  n={n}\n")

        for name, entries in slices.items():
            f.write(f"\nAUC by {name}:\n")
            for v, av, n in entries:
                s = "nan" if (av != av) else f"{av:.3f}"
                f.write(f"  {v:>10}  auc={s}  n={n}\n")

        if bestJ:
            f.write("\nBest threshold by Youden's J (max TPR−FPR):\n")
            f.write(f"  threshold={bestJ['threshold']:.6f}  "
                    f"precision={bestJ['precision']:.3f}  recall={bestJ['recall']:.3f}  "
                    f"F1={bestJ['f1']:.3f}  accuracy={bestJ['accuracy']:.3f}  "
                    f"TPR={bestJ['tpr']:.3f}  FPR={bestJ['fpr']:.3f}\n")
        if bestF1:
            f.write("\nBest threshold by F1:\n")
            f.write(f"  threshold={bestF1['threshold']:.6f}  "
                    f"precision={bestF1['precision']:.3f}  recall={bestF1['recall']:.3f}  "
                    f"F1={bestF1['f1']:.3f}  accuracy={bestF1['accuracy']:.3f}  "
                    f"TPR={bestF1['tpr']:.3f}  FPR={bestF1['fpr']:.3f}\n")

    # ROC curve for combo (optional)
    try:
        import matplotlib.pyplot as plt
        if np.unique(y).size == 2:
            fpr, tpr, _ = roc_curve(y, S["combo"])
            roc_auc = sk_auc(fpr, tpr)
            plt.figure()
            plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
            plt.plot([0,1],[0,1],'--')
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("Combo Signal ROC")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(RES_DIR / "roc.png", dpi=160)
            plt.close()
    except Exception:
        pass

    print("Wrote results/metrics.csv and results/summary.txt")
    print("If present, a ROC curve was saved to results/roc.png")

if __name__ == "__main__":
    main()

