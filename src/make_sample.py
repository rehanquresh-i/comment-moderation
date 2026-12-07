import pandas as pd

test = pd.read_csv("data/test_split.csv")
toxic = test[test["is_toxic"] == 1].sample(50, random_state=42)
clean = test[test["is_toxic"] == 0].sample(450, random_state=42)

sample = pd.concat([toxic, clean]).sample(frac=1, random_state=42).reset_index(drop=True)
sample.to_csv("data/eval_sample.csv", index=False)
print(len(sample), sample["is_toxic"].mean())