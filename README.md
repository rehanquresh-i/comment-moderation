# Hybrid Comment Moderation: Rules, Classic ML and an LLM

A moderation pipeline for a community platform that receives thousands of comments a day. Sending every comment to an LLM is expensive and slow, and a keyword filter blocks harmless comments while missing subtle abuse. This project combines three layers and sends **only ambiguous comments** to the expensive one. It is compared against an ML-only system and an LLM-only system on the same held-out comments.

**Design rule:** nothing is penalized automatically. "Hold" means the comment is hidden and queued for a human moderator, who makes the final decision.

## Results at a glance

Evaluated on a fixed 500-comment sample from the held-out test split (450 clean, 50 toxic). All three systems score the same comments.

| System | Precision | Recall | F1 | False pos. | False neg. | LLM calls | Est. cost per 10k comments | Avg latency |
|---|---|---|---|---|---|---|---|---|
| ML only (TF-IDF + logistic regression) | 0.769 | 0.60 | 0.674 | 9 | 20 | 0 | $0 | 0.5 ms |
| LLM only | 0.537 | 0.88 | 0.667 | 38 | 6 | 500 | $0.65 | 346 ms |
| **Hybrid (rules, ML, LLM for uncertain cases)** | 0.750 | 0.90 | **0.818** | 15 | 5 | **59** | **$0.08** | 52 ms |

- The hybrid has roughly the precision of the ML model and the recall of the LLM, using **88% fewer LLM calls** than LLM-only (59 vs. 500).
- F1 with 95% bootstrap confidence intervals: ML only 0.674 (0.548 to 0.777), LLM only 0.667 (0.569 to 0.753), hybrid 0.818 (0.731 to 0.892). The intervals overlap, but in a paired bootstrap over the same comments the hybrid beat ML-only in 99.6% of resamples and LLM-only in 100%.
- Costs are **estimates**: measured token counts multiplied by reference prices ($0.10 per 1M input tokens, $0.40 per 1M output tokens, the published price of a small paid model). The actual calls ran on a free tier.

See "Limitations" before reading too much into the size of the gap.

## Architecture

```mermaid
flowchart TD
    A[Incoming comment] --> B{Rule matches?}
    B -- yes --> H[Hold for human review]
    B -- no --> C[TF-IDF + logistic regression]
    C -- "p below 0.2" --> OK[Allow]
    C -- "p at or above 0.8" --> H
    C -- "p between 0.2 and 0.8" --> D[LLM review]
    D -- toxic --> H
    D -- not toxic --> OK
    D -- error --> H
```

## Data

- **Jigsaw Toxic Comment Classification Challenge**: Wikipedia talk-page comments with human labels for toxic, severe toxic, obscene, threat, insult and identity hate. Accessed through Kaggle.
- 159,571 comments. The binary label `is_toxic` is 1 if any of the six labels is set (about 10.2% of comments).
- Stratified 70/15/15 train/validation/test split (seed 42). Thresholds and rules were tuned on train and validation. The test split was used for the final comparison and for the bias check.

## The three layers

1. **Rules.** Six high-precision regular expressions (direct threats, "kill yourself", and a few clear insults). On validation they fired on about 1.2% of comments with 96.7% precision and caught about 11% of all toxic comments. Cheap, instant and almost always right.
2. **Classic ML.** TF-IDF (1-2 grams) plus logistic regression with balanced class weights. Validation ROC-AUC 0.974; best F1 on validation is 0.79 at a 0.7 threshold.
3. **LLM review.** `openai/gpt-oss-120b` on Groq, temperature 0, returns JSON (verdict, category, confidence, short reason). Comments are truncated to 1,000 characters. The prompt asks it to flag abuse and threats but not polite disagreement, sarcasm without abuse, or quoted abuse.

**Choosing the uncertain band.** I tried several probability bands on validation. Sending comments with ML probability between 0.2 and 0.8 to the LLM routes about 12% of traffic to it and reduces the errors made outside the band from about 977 (ML alone at its best threshold) to about 377.

## What I found

- **LLM-only over-flags.** Its 38 false positives include many comments that are rude or hostile but were not labeled toxic by the human raters. Part of this is a mismatch between the LLM's idea of "toxic" and the annotators', and part is label noise.
- **The labels are noisy.** Several comments the rules flagged as "clean errors" were obviously abusive, so measured precision is probably a lower bound.
- **The LLM fixed 19 ML mistakes on the sample.** It caught comments with no profanity (for example a veiled threat and an accusation of racism) that the ML model scored below the threshold, and it cleared a clean comment (a table of episode listings) that the ML model had flagged.
- **A veiled threat with no keywords** ("I know where you live...") was sent to the LLM by the ML model's uncertainty and correctly held.

## Bias check: identity terms

On the full test split, 1.7% of clean comments are wrongly flagged by the ML model at its best threshold. For clean comments that mention certain identity terms, the rate is much higher:

| Term | Clean comments wrongly flagged | Share of comments with the term that are toxic |
|---|---|---|
| homosexual | 23.5% (4 of 17) | 43% |
| gay | 17.8% (8 of 45) | 63% |
| atheist | 9.1% (2 of 22) | 21% |
| woman | 5.5% (4 of 73) | 23% |
| jew | 5.4% (6 of 111) | 19% |

The training data uses some of these words as insults, so the model partly learned to treat the word itself as a warning sign. The counts are small, so the exact percentages are uncertain, but the gap for the first two terms is far too large to be chance. In this system the cost is extra moderator review time, not automatic penalties.

## An experiment that did not work: an identity-term guard

I tested sending identity-term comments with an ML probability between 0.8 and 0.95 to the LLM (instead of straight to human review), on the validation split so the test split stayed untouched. Of 67 such comments, the LLM cleared 10 of 29 truly clean ones (fewer unnecessary flags) but also cleared 6 of 38 truly toxic ones (new misses). Most of those 6 were borderline: harsh criticism, or discussion of identity topics without a direct insult. Only at a self-reported confidence of 0.99 or more did it clear 3 clean and 0 toxic comments, which is too few to trust and would be tuning a cutoff on the same data. I did not add the guard to the pipeline. Missing toxic comments is costlier than an unnecessary review, so a guard like this needs a much more selective signal.

## Limitations

- **Small evaluation sample.** The LLM comparison uses 500 comments (50 toxic) because of free-tier limits, so each missed toxic comment moves recall by 2 points and the exact margins are uncertain.
- **The sample is probably unlucky for ML-only.** ML-only scored F1 0.674 here but about 0.79 on the full validation set at the same threshold, so the true gap to the hybrid is likely smaller than the table suggests. The direction of the result (hybrid ahead) is what I would trust.
- **Noisy labels** put a ceiling on every metric.
- **One dataset, one language, one platform style** (English Wikipedia talk pages). Results may not transfer to other communities.
- **The LLM prompt was not tuned.** I wrote it once before seeing results. Editing it after reading errors would require re-evaluating on a fresh sample.
- **The cost column is an estimate** at reference prices, not money spent.

## Future work

- Use the LLM to prioritize the human review queue instead of clearing flagged comments, so it never causes a missed toxic comment.
- Tune the prompt on a separate development set, then re-evaluate on fresh comments.
- Run a larger evaluation and calibrate the LLM's confidence.
- Add the Civil Comments dataset for a more detailed identity analysis.

## Reproduce

```bash
pip install -r requirements.txt
# download train.csv (Jigsaw) into data/
# put GROQ_API_KEY=... in a .env file
python src/make_splits.py
python src/ml_model.py
python src/make_sample.py
python src/evaluate.py        # about 30 minutes, caches LLM answers
python src/analyze.py
python src/bias_check.py
```

## Repository layout

```
src/
  rules.py             rule layer
  ml_model.py          TF-IDF + logistic regression
  llm_review.py        LLM call with JSON output and token accounting
  pipeline.py          router: rules, ML, LLM, human queue
  evaluate.py          three-way comparison
  analyze.py           confidence intervals and error examples
  bias_check.py        identity-term false-flag analysis
  guard_experiment.py  identity-term guard experiment
results/               comparison, bias check and guard experiment tables
notebooks/             data exploration
```

Dataset: Jigsaw Toxic Comment Classification Challenge (Kaggle).
