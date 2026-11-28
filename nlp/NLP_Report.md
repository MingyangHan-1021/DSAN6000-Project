# NLP — Matching unlabeled messages to known intents with a vector store

**Wenhao Zhou** · DSAN 6000 final project

## Question

The stream arrives mostly unlabeled: about 30% of messages keep a manual intent
label and the rest do not. This part asks whether a message that no human has
labeled can still be routed to one of the 77 known intents, and how confidently.

## Method

1. Embed every Banking77 message with `all-MiniLM-L6-v2` (384 dimensions,
   L2-normalized), the same encoder Part A used for its semantic map.
2. Store the **10,003 training** sentences in a persistent Chroma collection with
   cosine distance. The test split is never indexed.
3. For a new message, embed it, retrieve the ten nearest neighbors, and sum their
   cosine similarities per intent to rank candidates. No classifier is trained.

The held-out test split (3,080 sentences) plays the role of incoming unlabeled
traffic. Code: `src/nlp/` (`embed.py`, `match.py`, `run.py`); rerun with
`python -m src.nlp.run --rebuild`.

## Results

| Measure | Value |
|---|---:|
| Top-1 accuracy (held-out) | **91.5%** |
| Top-3 accuracy (held-out) | **97.4%** |
| Supervised TF-IDF + logistic regression baseline | 89.06% |
| Auto-routed at 95% accuracy (cosine cutoff 0.83) | **83% of messages** |

Retrieval without training beats the supervised baseline on top-1 and nearly
saturates on top-3. The similarity score also gives an abstain option: at a 0.83
cutoff, 83% of messages are routed automatically at 95.1% accuracy and the rest
go to a person (Figure N1). The weakest intents are the transfer language that
Part B found difficult, `pending_transfer` (67.5%) and `declined_transfer`
(70.0%).

![N1 — accuracy against the share of messages routed automatically.](../figures/N1_retrieval_coverage.png)

New wording is the case that matters operationally (Figure N2). The vignette's
"Zimbabwe gold" is a currency that never appears in Banking77; the nearest
intents are `exchange_via_app` (0.62) and `fiat_currency_support`, i.e. the
foreign-exchange queue, although the message shares no keyword with the catalog.
Off-topic text scores far lower (0.29 for a weather question), so the cutoff
separates "new phrasing of a known intent" from "not a banking question".

![N2 — unseen wording and the nearest intents returned by the store.](../figures/N2_new_phrasings.png)

## Limits

- A cosine score is a ranking signal, not a calibrated probability; the 0.83
  cutoff must be re-checked on new data.
- Retrieval can only return an intent that already exists in the collection. A
  genuinely new intent maps to its nearest neighbor however poor the match,
  which is why the abstain path matters as much as the ranking.
- The evaluation uses Banking77 paraphrases. The course's synthetic messages
  (Jeff's data) are the first real test of unseen wording.

## Next step

When the synthetic Banking77 messages are released, re-run
`python -m src.nlp.run --rebuild`: the collection is rebuilt from whatever the
catalog contains, and every reported number above is regenerated, so only the
data source changes and not the pipeline.
