import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

df = pd.read_csv("data/train.csv")
df["is_toxic"] = (df[LABELS].sum(axis=1) > 0).astype(int)

train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["is_toxic"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["is_toxic"], random_state=42)

train_df.to_csv("data/train_split.csv", index=False)
val_df.to_csv("data/val_split.csv", index=False)
test_df.to_csv("data/test_split.csv", index=False)
print(len(train_df), len(val_df), len(test_df))