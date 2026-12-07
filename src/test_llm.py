import pandas as pd
from llm_review import review_comment

df = pd.read_csv("data/val_split.csv")
sample = pd.concat([
    df[df["is_toxic"] == 0].sample(5, random_state=7),
    df[df["is_toxic"] == 1].sample(5, random_state=7),
])

for _, row in sample.iterrows():
    out = review_comment(row["comment_text"])
    print("TRUE:", row["is_toxic"], "| LLM:", out["toxic"],
          "|", out["category"], "|", out["confidence"],
          "| tokens:", out["prompt_tokens"], "+", out["completion_tokens"],
          "|", round(out["latency_s"], 2), "s")
    print("   text:", row["comment_text"][:120].replace("\n", " "))
    print("   why :", out["reason"], "| error:", out["error"])