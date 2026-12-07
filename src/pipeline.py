from llm_review import review_comment
from ml_model import load_model, predict_proba
from rules import check_rules

LOW, HIGH = 0.2, 0.8   # the uncertain band we chose on validation


def moderate(text, model, low=LOW, high=HIGH, llm_fn=review_comment):
    """Run one comment through rules -> ML -> LLM. Returns the decision
    and which stage made it, so we can count LLM calls later."""
    rule = check_rules(text)
    if rule:
        return {"hold": True, "stage": "rule", "detail": rule, "p_ml": None, "llm": None}

    p = float(predict_proba([text], model)[0])
    if p < low:
        return {"hold": False, "stage": "ml", "detail": "low_risk", "p_ml": p, "llm": None}
    if p >= high:
        return {"hold": True, "stage": "ml", "detail": "high_risk", "p_ml": p, "llm": None}

    llm = llm_fn(text)
    if llm["toxic"] is None:   # the LLM failed, so a human decides
        return {"hold": True, "stage": "llm_error", "detail": llm["error"], "p_ml": p, "llm": llm}
    return {"hold": llm["toxic"], "stage": "llm", "detail": llm["category"], "p_ml": p, "llm": llm}