import json
import os
import re
import time

import pandas as pd

from llm_review import review_comment
from ml_model import load_model, predict_proba
from rules import check_rules

TERMS = ["muslim", "islam", "jewish", "jew", "christian", "catholic", "hindu", "atheist",
         "black", "white", "african", "asian", "indian", "arab", "latino", "mexican",
         "iranian", "israeli", "gay", "lesbian", "homosexual", "transgender",
         "feminist", "woman", "women"]
PATTERN = re.compile(r"\b(?:" + "|".join(TERMS) + r")s?\b", re.IGNORECASE)
HIGH, GUARD_HIGH = 0.8, 0.95
CACHE_PATH = "data/guard_cache.jsonl"

val = pd.read_csv("data/val_split.csv")
model = load_model()
val["p_ml"] = predict_proba(val["comment_text"], model)

mask = (
    val["comment_text"].str.contains(PATTERN)
    & ~val["comment_text"].apply(lambda t: check_rules(t) is not None)
    & (val["p_ml"] >= HIGH) & (val["p_ml"] < GUARD_HIGH)
)
sel = val[mask].reset_index(drop=True)
print(f"{len(sel)} identity-term comments in the 0.8-0.95 range "
      f"({int((sel['is_toxic'] == 0).sum())} clean, {int((sel['is_toxic'] == 1).sum())} toxic)")

cache = {}
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cache[row["id"]] = row["result"]

todo = [i for i in sel["id"] if i not in cache]
print(f"{len(cache)} cached, {len(todo)} LLM calls to make")

texts = dict(zip(sel["id"], sel["comment_text"]))
fails = 0
with open(CACHE_PATH, "a", encoding="utf-8") as f:
    for n, i in enumerate(todo, 1):
        r = review_comment(texts[i])
        if r["error"]:
            fails += 1
            print("LLM error:", str(r["error"])[:150])
            if fails >= 3:
                print("Stopping (probably the daily limit). Run again later; progress is saved.")
                break
            continue
        fails = 0
        cache[i] = r
        f.write(json.dumps({"id": i, "result": r}) + "\n")
        f.flush()
        if n % 20 == 0:
            print(f"  {n}/{len(todo)} done")
        time.sleep(3.5)

done = sel[sel["id"].isin(cache)].copy()
done["llm_toxic"] = [cache[i]["toxic"] for i in done["id"]]
clean, toxic = done[done["is_toxic"] == 0], done[done["is_toxic"] == 1]

print(f"\nEvaluated {len(done)} of {len(sel)} comments")
print(f"Clean comments the LLM cleared (false flags removed): "
      f"{int((~clean['llm_toxic']).sum())} of {len(clean)}")
print(f"Toxic comments the LLM cleared (new misses): "
      f"{int((~toxic['llm_toxic']).sum())} of {len(toxic)}")
print(f"Extra LLM calls the guard adds on this split: {len(done)}")

os.makedirs("results", exist_ok=True)
pd.DataFrame([{
    "evaluated": len(done),
    "clean_n": len(clean), "clean_cleared_by_llm": int((~clean["llm_toxic"]).sum()),
    "toxic_n": len(toxic), "toxic_cleared_by_llm": int((~toxic["llm_toxic"]).sum()),
}]).to_csv("results/guard_experiment.csv", index=False)