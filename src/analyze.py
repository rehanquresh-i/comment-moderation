import numpy as np
import pandas as pd
import sys
sys.stdout.reconfigure(encoding="utf-8")


ev = pd.read_csv("results/predictions.csv")
y = ev["is_toxic"].values
systems = {
    "ML only": ev["ml_pred"].values,
    "LLM only": ev["llm_pred"].values,
    "Hybrid": ev["hybrid_pred"].values,
}


def f1(y, p):
    tp = ((y == 1) & (p == 1)).sum()
    fp = ((y == 0) & (p == 1)).sum()
    fn = ((y == 1) & (p == 0)).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


# --- bootstrap confidence intervals ---
rng = np.random.default_rng(0)
n = len(y)
boots = {k: [] for k in systems}
for _ in range(2000):
    idx = rng.integers(0, n, n)
    for k, p in systems.items():
        boots[k].append(f1(y[idx], p[idx]))

print("F1 with 95% confidence intervals")
for k, v in boots.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"  {k:9} {f1(y, systems[k]):.3f}  ({lo:.3f} - {hi:.3f})")

h = np.array(boots["Hybrid"])
print("\nShare of resamples where the hybrid beats:")
print("  ML only :", round((h > np.array(boots["ML only"])).mean(), 3))
print("  LLM only:", round((h > np.array(boots["LLM only"])).mean(), 3))


# --- examples for the README ---
def show(title, mask, k=8):
    print(f"\n=== {title} ({int(mask.sum())} total) ===")
    for _, r in ev[mask].head(k).iterrows():
        text = r["comment_text"][:160].replace("\n", " ")
        print(f"- [p_ml={r['p_ml']:.2f} stage={r['hybrid_stage']}] {text}")


show("LLM-only false positives", (ev["llm_pred"] == 1) & (ev["is_toxic"] == 0))
show("Hybrid false positives", (ev["hybrid_pred"] == 1) & (ev["is_toxic"] == 0))
show("Hybrid false negatives", (ev["hybrid_pred"] == 0) & (ev["is_toxic"] == 1))
show("LLM fixed an ML mistake",
     (ev["hybrid_stage"] == "llm") & (ev["ml_pred"] != ev["is_toxic"]) & (ev["hybrid_pred"] == ev["is_toxic"]))