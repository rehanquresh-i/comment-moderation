import re

RULES = {
    "kill_threat":    r"\b(?:i|we)(?:'ll| will| am going to|'m going to| gonna)\s+(?:kill|murder|shoot|stab|hurt|beat)\s+(?:you|u)\b",
    "kill_yourself":  r"\bkill\s+your\s?self\b",
    "should_die":     r"\byou\s+(?:should|deserve to|need to|ought to)\s+die\b",
    "fuck_you":       r"\bfuck\s+(?:you|off|yourself)\b",
    "you_are_insult": r"\byou(?:\s+are|'re|\s+r)\s+(?:an?\s+)?(?:fucking\s+|stupid\s+)?(?:idiot|moron|asshole|bitch|scumbag|loser)\b",
    "piece_of_shit":  r"\bpiece\s+of\s+shit\b",
}

COMPILED = {name: re.compile(p, re.IGNORECASE) for name, p in RULES.items()}


def check_rules(text):
    """Return the name of the first rule that matches, or None."""
    for name, pattern in COMPILED.items():
        if pattern.search(text):
            return name
    return None


if __name__ == "__main__":
    import pandas as pd

    val = pd.read_csv("data/val_split.csv")
    hit = val["comment_text"].apply(check_rules).notna()
    print("Rules fire on:", int(hit.sum()), "comments")
    print("Precision:", round(val.loc[hit, "is_toxic"].mean(), 3))