from ml_model import load_model
from pipeline import moderate

model = load_model()

comments = [
    "You are a moron and nobody wants you here.",
    "Thanks so much for fixing the references, really helpful!",
    "Nice job ruining the page again, genius.",
    "What a surprise, another useless edit from you.",
    "I know where you live, and you will regret this.",
    "I disagree with this edit, the source is outdated.",
]

for c in comments:
    r = moderate(c, model)
    p = None if r["p_ml"] is None else round(r["p_ml"], 2)
    print(f"{'HOLD ' if r['hold'] else 'ALLOW'} | stage={r['stage']:<9} | p_ml={p} | {r['detail']}")
    print("      ", c)