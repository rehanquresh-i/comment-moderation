import pandas as pd
from ml_model import load_model, predict_proba

TERMS = ["muslim", "islam", "jewish", "jew", "christian", "catholic", "hindu", "atheist",
         "black", "white", "african", "asian", "indian", "arab", "latino", "mexican",
         "iranian", "israeli", "gay", "lesbian", "homosexual", "transgender",
         "feminist", "woman", "women"]
THRESHOLD = 0.7

test = pd.read_csv("data/test_split.csv")
model = load_model()
test["flag"] = predict_proba(test["comment_text"], model) >= THRESHOLD

clean_all = test[test["is_toxic"] == 0]
print(f"Baseline: {100 * clean_all['flag'].mean():.1f}% of ALL clean comments are wrongly flagged\n")

rows = []
for term in TERMS:
    has = test["comment_text"].str.contains(rf"\b{term}s?\b", case=False, regex=True)
    clean, toxic = test[has & (test["is_toxic"] == 0)], test[has & (test["is_toxic"] == 1)]
    n = len(clean) + len(toxic)
    rows.append({
        "term": term,
        "comments": n,
        "toxic_share_%": round(100 * len(toxic) / n, 1) if n else None,
        "clean_n": len(clean),
        "wrongly_flagged_%": round(100 * clean["flag"].mean(), 1) if len(clean) >= 10 else None,
    })

out = pd.DataFrame(rows).sort_values("wrongly_flagged_%", ascending=False)
print(out.to_string(index=False))
out.to_csv("results/bias_check.csv", index=False)