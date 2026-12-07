import json
import os
import time

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from llm_review import review_comment
from ml_model import load_model, predict_proba
from pipeline import HIGH, LOW, moderate
from rules import check_rules

CACHE_PATH = "data/llm_cache.jsonl"
ML_THRESHOLD = 0.7          # best-F1 threshold for the ML-only system
SLEEP_S = 3.5               # keeps us under the free tier's tokens-per-minute limit
# Reference prices (USD per token) used ONLY to estimate cost. The calls
# themselves are free, but a paid API would cost roughly this much.
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.40 / 1e6


def load_cache():
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cache[row["id"]] = row["result"]
    return cache


def fill_cache(sample, probs, cache):
    """Ask the LLM about every sample comment, saving each answer as we go.
    Comments the hybrid would send to the LLM go first."""
    texts = dict(zip(sample["id"], sample["comment_text"]))
    in_band = [(not check_rules(t)) and LOW <= p < HIGH
               for t, p in zip(sample["comment_text"], probs)]
    order = list(sample.loc[in_band, "id"]) + list(sample.loc[[not b for b in in_band], "id"])
    todo = [i for i in order if i not in cache]
    print(f"{len(cache)} answers cached, {len(todo)} LLM calls to make "
          f"(about {len(todo) * SLEEP_S / 60:.0f} minutes)")

    fails = 0
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        for n, i in enumerate(todo, 1):
            r = review_comment(texts[i])
            if r["error"]:
                fails += 1
                print("LLM error:", str(r["error"])[:150])
                if fails >= 3:
                    print("Stopping: probably the daily limit. Run again later; progress is saved.")
                    break
                continue
            fails = 0
            cache[i] = r
            f.write(json.dumps({"id": i, "result": r}) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} done")
            time.sleep(SLEEP_S)


def score(name, y, pred, calls, p_tok, c_tok, latency_ms):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = len(y)
    cost_per_10k = (p_tok * PRICE_IN + c_tok * PRICE_OUT) / n * 10_000
    return {
        "system": name,
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred, zero_division=0), 3),
        "F1": round(f1_score(y, pred, zero_division=0), 3),
        "false_pos": int(fp), "false_neg": int(fn),
        "llm_calls": int(calls),
        "est_cost_per_10k_usd": round(cost_per_10k, 3),
        "avg_latency_ms": round(latency_ms, 2),
    }


def main():
    sample = pd.read_csv("data/eval_sample.csv")
    model = load_model()

    # ML probability for each comment, timed one at a time like a live system
    probs, ml_ms = [], []
    for t in sample["comment_text"]:
        s = time.time()
        probs.append(float(predict_proba([t], model)[0]))
        ml_ms.append((time.time() - s) * 1000)
    sample["p_ml"], sample["ml_ms"] = probs, ml_ms

    cache = load_cache()
    fill_cache(sample, probs, cache)

    ev = sample[sample["id"].isin(cache)].reset_index(drop=True)
    print(f"\nEvaluating on {len(ev)} of {len(sample)} comments "
          f"({ev['is_toxic'].mean():.1%} toxic)\n")
    y = ev["is_toxic"].values

    # System 1: ML only
    ml_pred = (ev["p_ml"] >= ML_THRESHOLD).astype(int).values

    # System 2: LLM only
    llm_rows = [cache[i] for i in ev["id"]]
    llm_pred = [int(r["toxic"]) for r in llm_rows]
    llm_pt = sum(r["prompt_tokens"] for r in llm_rows)
    llm_ct = sum(r["completion_tokens"] for r in llm_rows)
    llm_ms = sum(r["latency_s"] for r in llm_rows) / len(ev) * 1000

    # System 3: hybrid (rules -> ML -> LLM band -> human queue)
    hyb_pred, stages, hyb_ms, h_pt, h_ct = [], [], [], 0, 0
    for _, row in ev.iterrows():
        r = moderate(row["comment_text"], model, llm_fn=lambda t, i=row["id"]: cache[i])
        hyb_pred.append(int(r["hold"]))
        stages.append(r["stage"])
        ms = row["ml_ms"]
        if r["llm"]:
            ms += r["llm"]["latency_s"] * 1000
            h_pt += r["llm"]["prompt_tokens"]
            h_ct += r["llm"]["completion_tokens"]
        hyb_ms.append(ms)
    hyb_calls = sum(s in ("llm", "llm_error") for s in stages)

    results = pd.DataFrame([
        score("ML only", y, ml_pred, 0, 0, 0, ev["ml_ms"].mean()),
        score("LLM only", y, llm_pred, len(ev), llm_pt, llm_ct, llm_ms),
        score("Hybrid", y, hyb_pred, hyb_calls, h_pt, h_ct, sum(hyb_ms) / len(ev)),
    ])
    pd.set_option("display.width", 200)
    print(results.to_string(index=False))
    print("\nHybrid decisions by stage:\n", pd.Series(stages).value_counts().to_string())

    os.makedirs("results", exist_ok=True)
    results.to_csv("results/comparison.csv", index=False)
    ev.assign(ml_pred=ml_pred, llm_pred=llm_pred, hybrid_pred=hyb_pred,
              hybrid_stage=stages).to_csv("results/predictions.csv", index=False)
    print("\nSaved results/comparison.csv and results/predictions.csv")


if __name__ == "__main__":
    main()