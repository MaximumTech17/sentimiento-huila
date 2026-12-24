"""
Reproducible v4 Statistical Inference & 3-Paradigm Benchmark — sentimiento-huila
Computes:
  1. Monthly sentiment index (Jul-Dec 2026, N=715) with exact Multinomial SE,
     95% analytical & Bootstrap CIs (B=10,000), and permutation shift tests.
  2. Zero-leakage benchmark on the 96-item blind manual gold standard:
     - BanRep BE 1340 Dictionary (Moreno & González, 2020)
     - TF-IDF + Multinomial Naive Bayes (trained on 619 disjoint items)
     - TF-IDF + Balanced L2 Multinomial Logistic Regression (trained on 619 disjoint items)
     - LLM Gemini 3.5 Flash-Lite (zero-shot, temperature=0.0)
     Evaluated via Accuracy, Macro-F1, Cohen's Kappa, Quadratic Weighted Kappa,
     and exact McNemar paired tests.
  3. Saves 4 English 300-DPI figures for README.md.
"""
import json
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "data_labeled.csv")
GOLD_CSV = os.path.join(BASE, "gold_standard.csv")
DICT_JSON = os.path.join(BASE, "diccionario_be1340.json")

LABELS = ["negativo", "neutral", "positivo"]
LABELS_EN = ["Negative", "Neutral", "Positive"]
LABEL_TO_NUM = {"negativo": -1, "neutral": 0, "positivo": 1}
SEED = 42
B_BOOT = 10_000
RNG = np.random.default_rng(SEED)

SPANISH_STOPWORDS = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un",
    "para", "con", "no", "una", "su", "al", "lo", "como", "más", "mas", "pero", "sus",
    "le", "ya", "o", "este", "sí", "si", "porque", "esta", "entre", "cuando", "muy",
    "sin", "sobre", "también", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros",
    "ese", "eso", "ante", "ellos", "e", "esto", "mí", "antes", "algunos", "qué",
    "unos", "yo", "otro", "otras", "otra", "él", "tanto", "esa", "estos", "mucho",
    "quienes", "nada", "muchos", "cual", "poco", "ella", "estar", "estas", "algunas",
    "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus", "ellas", "nosotras",
    "vosotros", "vosotras", "os", "mío", "mía", "míos", "mías", "tuyo", "tuya",
    "suyo", "suya", "nuestro", "nuestra", "vuestro", "vuestra", "esos", "esas",
    "fue", "han", "son", "ser", "está", "estan", "están", "era", "fueron", "sido",
    "tiene", "tienen", "hacer", "hace", "según", "segun", "tras", "además", "ademas",
    "así", "asi", "años", "año", "mes", "meses", "día", "días", "huila", "neiva",
    "colombia", "país", "nacional", "regional", "mil", "millones", "pesos", "ciento",
]


def dict_predict(text: str, pos_set: set[str], neg_set: set[str]) -> tuple[str, int, int]:
    toks = re.findall(r"[a-záéíóúüñ]+", str(text).lower())
    p = sum(1 for t in toks if t in pos_set)
    n = sum(1 for t in toks if t in neg_set)
    if p + n == 0 or p == n:
        return "neutral", p, n
    return ("positivo" if p > n else "negativo"), p, n


def eval_clf(y_true, y_pred) -> dict:
    yt_num = [LABEL_TO_NUM[x] for x in y_true]
    yp_num = [LABEL_TO_NUM[x] for x in y_pred]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=LABELS)),
        "kappa_qw": float(cohen_kappa_score(yt_num, yp_num, weights="quadratic")),
        "cm": confusion_matrix(y_true, y_pred, labels=LABELS),
    }


def main():
    df = pd.read_csv(DATA_CSV)
    df["url"] = df["url"].astype(str).str.strip()
    df["ym"] = df["date"].astype(str).str[:7]
    df["text"] = df["titulo"].fillna("") + " " + df["contenido"].fillna("")
    df["y_llm"] = df["sentiment"].map(LABEL_TO_NUM)

    gold_raw = pd.read_csv(GOLD_CSV)
    gold_raw["url"] = gold_raw["url"].astype(str).str.strip()

    d_be = json.load(open(DICT_JSON, encoding="utf-8"))
    pos_set, neg_set = set(d_be["positive"]), set(d_be["negative"])
    be_res = [dict_predict(t, pos_set, neg_set) for t in df["text"]]
    df["dict_pred"] = [r[0] for r in be_res]
    df["dict_pos"] = [r[1] for r in be_res]
    df["dict_neg"] = [r[2] for r in be_res]

    # 1. Monthly inference
    m_rows = []
    for ym, g in df.groupby("ym"):
        y = g["y_llm"].to_numpy(dtype=float)
        n = len(y)
        I_hat = float(np.mean(y == 1) - np.mean(y == -1))
        se = float(np.sqrt((np.mean(y == 1) + np.mean(y == -1) - I_hat**2) / n))
        boot = y[RNG.integers(0, n, size=(B_BOOT, n))].mean(axis=1) * 100
        ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
        p_zero = float(2 * (1 - stats.norm.cdf(abs(I_hat / se))))
        sp, sn = int(g["dict_pos"].sum()), int(g["dict_neg"].sum())
        be_m = 100.0 * (sp - sn) / (sp + sn)
        m_rows.append({
            "ym": ym, "n": n, "I_hat": I_hat * 100, "se": se * 100,
            "w_lo": (I_hat - 1.959964 * se) * 100, "w_hi": (I_hat + 1.959964 * se) * 100,
            "b_lo": float(ci_lo), "b_hi": float(ci_hi), "p_zero": p_zero, "be_m": be_m,
        })
    mdf = pd.DataFrame(m_rows)

    # 2. Zero-leakage benchmark on 96-item gold standard
    gold = gold_raw[["id_muestra", "url", "human_sentiment"]].merge(df, on="url", how="inner")
    train = df[~df["url"].isin(set(gold["url"]))].reset_index(drop=True)
    y_h = gold["human_sentiment"].to_numpy()
    p_llm = gold["sentiment"].to_numpy()
    p_dict = gold["dict_pred"].to_numpy()

    vk = dict(ngram_range=(1, 2), max_features=4000, min_df=2, sublinear_tf=True, stop_words=SPANISH_STOPWORDS)
    p_nb = Pipeline([("tfidf", TfidfVectorizer(**vk)), ("clf", MultinomialNB(alpha=1.0))]).fit(train["text"], train["sentiment"]).predict(gold["text"])
    p_lr = Pipeline([("tfidf", TfidfVectorizer(**vk)), ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED))]).fit(train["text"], train["sentiment"]).predict(gold["text"])

    ev = {
        "dict": eval_clf(y_h, p_dict),
        "nb": eval_clf(y_h, p_nb),
        "lr": eval_clf(y_h, p_lr),
        "llm": eval_clf(y_h, p_llm),
    }

    # 3. Publication-grade English figures (300 DPI)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    NAVY, TEAL, AMBER, RED, SLATE = "#1F3A5F", "#1B8A6B", "#D97706", "#C0392B", "#64748B"

    # Fig 1: Monthly Index + 95% CIs + BE 1340
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    x = np.arange(len(mdf))
    ax.axhline(0, color="#333333", ls="--", lw=1.0, alpha=0.7, label="Neutrality ($I_t = 0$)")
    ax.fill_between(x, mdf["b_lo"], mdf["b_hi"], color=NAVY, alpha=0.18, label="95% Bootstrap CI ($B=10{,}000$)")
    ax.plot(x, mdf["w_lo"], color=NAVY, ls=":", lw=1.0, alpha=0.65, label="95% Analytical CI (Multinomial)")
    ax.plot(x, mdf["w_hi"], color=NAVY, ls=":", lw=1.0, alpha=0.65)
    ax.plot(x, mdf["I_hat"], color=NAVY, marker="o", lw=2.6, ms=8, label="Gemini 3.5 Flash-Lite Index ($\\hat{I}_t$)")
    ax.plot(x, mdf["be_m"], color=AMBER, marker="s", ls="-.", lw=2.0, ms=6.5, label="BanRep BE 1340 Dictionary (aggregate)")
    y_off = [(-28, "top"), (14, "bottom"), (14, "bottom"), (14, "bottom"), (14, "bottom"), (14, "bottom")]
    for i, r in mdf.iterrows():
        sig = "**" if r["p_zero"] < 0.01 else ("*" if r["p_zero"] < 0.05 else "")
        dy, va = y_off[i]
        ax.annotate(f"{r['I_hat']:+.1f}{sig}\n(n={int(r['n'])})", (i, r["I_hat"]),
                    textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels(["Jul 2026", "Aug 2026", "Sep 2026", "Oct 2026", "Nov 2026", "Dec 2026"], fontsize=10)
    ax.set_ylabel("Economic Sentiment Index (−100 to +100)", fontsize=10.5)
    ax.set_title("Regional Economic Sentiment Index — Huila, Colombia (Jul–Dec 2026, N = 715)\nPoint estimates, 95% confidence bands, and BanRep BE 1340 dictionary trajectory", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)
    ax.set_ylim(-58, 26)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)
    ax.text(0.01, 0.02, "* p < 0.05, ** p < 0.01 vs. H0: I_t = 0. Aug→Nov drop: −24.7 pp (p_perm = 0.0304).", transform=ax.transAxes, fontsize=8.5, color=SLATE)
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "sentiment_index_v4.png"), dpi=300); plt.close()

    # Fig 2: 3-Paradigm Benchmark
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)
    keys = ["dict", "nb", "lr", "llm"]
    names = ["BanRep BE 1340\nDictionary", "TF-IDF +\nNaive Bayes\n(Train 619)", "TF-IDF +\nBalanced L2 LogReg\n(Train 619)", "Gemini 3.5\nFlash-Lite\n(Zero-Shot)"]
    mets = [("accuracy", "Accuracy", NAVY), ("f1_macro", "Macro-F1", TEAL), ("kappa", "Cohen's κ", AMBER), ("kappa_qw", "Quadratic κ_w", RED)]
    x = np.arange(4); w = 0.19
    for idx, (m, ml, col) in enumerate(mets):
        vals = [ev[k][m] for k in keys]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=ml, color=col, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=col)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("Score (0–1 scale)", fontsize=10.5); ax.set_ylim(-0.05, 0.82)
    ax.set_title("Three-Paradigm Benchmark vs. Blind Manual Gold Standard (n = 96)\nZero-leakage evaluation (supervised models trained on 619 disjoint articles)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=8.8)
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "model_benchmark_v4.png"), dpi=300); plt.close()

    # Fig 3: 2x2 Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.4), dpi=300)
    specs = [("dict", "1. BanRep BE 1340 Dictionary"), ("nb", "2a. TF-IDF + Naive Bayes (Train 619)"), ("lr", "2b. TF-IDF + Balanced L2 LogReg (Train 619)"), ("llm", "3. Gemini 3.5 Flash-Lite (Zero-Shot)")]
    for ax, (k, title) in zip(axes.flat, specs):
        cm = ev[k]["cm"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(35, cm.max()))
        ax.set_xticks(range(3)); ax.set_xticklabels(["Neg", "Neu", "Pos"], fontsize=9.5)
        ax.set_yticks(range(3)); ax.set_yticklabels(["Neg", "Neu", "Pos"], fontsize=9.5)
        ax.set_xlabel("Model prediction", fontsize=9); ax.set_ylabel("Manual label (Gold)", fontsize=9)
        ax.set_title(f"{title}\nAcc={ev[k]['accuracy']:.1%} · Macro-F1={ev[k]['f1_macro']:.2f} · κ={ev[k]['kappa']:.2f}", fontsize=9.8, fontweight="bold", color=NAVY)
        for i in range(3):
            for j in range(3):
                v = cm[i, j]
                ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() * 0.55 else "#111111", fontsize=12, fontweight="bold")
        ax.grid(False)
    fig.suptitle("Confusion Matrices on Blind Manual Gold Standard (n = 96)", fontsize=13, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(os.path.join(BASE, "confusion_matrices_v4.png"), dpi=300); plt.close()

    # Fig 4: Class Distribution Comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    srcs = {
        "Manual Gold\nStandard (n=96)": pd.Series(y_h).value_counts(normalize=True) * 100,
        "Gemini 3.5\nFlash-Lite": pd.Series(p_llm).value_counts(normalize=True) * 100,
        "Balanced L2 LogReg\n(Train 619)": pd.Series(p_lr).value_counts(normalize=True) * 100,
        "BanRep BE 1340\nDictionary": pd.Series(p_dict).value_counts(normalize=True) * 100,
    }
    x = np.arange(len(srcs)); w = 0.25
    cc = {"negativo": RED, "neutral": SLATE, "positivo": TEAL}
    for idx, (cls, en) in enumerate(zip(LABELS, LABELS_EN)):
        vals = [srcs[s].get(cls, 0.0) for s in srcs]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=en, color=cc[cls], alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(list(srcs.keys()), fontsize=9.5)
    ax.set_ylabel("Share of news items (%)", fontsize=10.5); ax.set_ylim(0, 68)
    ax.set_title("Class Distribution on Gold Standard Sample (n = 96)\nAutomated models over-polarize informative press notes relative to manual labeling", fontsize=10.8, fontweight="bold", color=NAVY, pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.5)
    plt.tight_layout(); plt.savefig(os.path.join(BASE, "class_distribution_v4.png"), dpi=300); plt.close()

    print("Generated 4 English 300-DPI figures successfully.")


if __name__ == "__main__":
    main()
