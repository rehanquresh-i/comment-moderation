import json
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

val = pd.read_csv("data/val_split.csv")
rows = []
with open("data/guard_cache.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        rows.append({"id": r["id"], "llm_toxic": r["result"]["toxic"],
                     "conf": r["result"]["confidence"], "reason": r["result"]["reason"]})
d = val.merge(pd.DataFrame(rows), on="id")
cleared = d[~d["llm_toxic"]]

print("LLM said 'not toxic' on", len(cleared), "comments\n")
print("min confidence | clean cleared | toxic cleared")
for c in [0.5, 0.8, 0.9, 0.95, 0.99]:
    sub = cleared[cleared["conf"] >= c]
    print(f"     {c:<9} | {int((sub['is_toxic'] == 0).sum()):>13} | {int((sub['is_toxic'] == 1).sum()):>13}")

print("\nToxic comments the LLM wrongly cleared:")
for _, r in cleared[cleared["is_toxic"] == 1].iterrows():
    print(f"- conf={r['conf']:.2f} | {r['comment_text'][:150]!r} | LLM: {r['reason']}")