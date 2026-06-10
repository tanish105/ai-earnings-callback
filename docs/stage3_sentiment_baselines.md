# Stage 3 Financial Sentiment Baselines

Stage 3 adds an explainable dictionary-based sentiment baseline using the Loughran-McDonald financial sentiment categories.

## Dictionary Source

The implementation supports the official Notre Dame Loughran-McDonald Master Dictionary CSV.

Expected local path:

```text
data/raw/Loughran-McDonald_MasterDictionary_1993-2025.csv
```

Official source page:

```text
https://sraf.nd.edu/loughranmcdonald-master-dictionary/
```

If the full dictionary is not present, the scorer falls back to:

```text
config/loughran_mcdonald_seed.csv
```

The seed lexicon is only for development and tests. It is not a replacement for the full research dictionary.

## Categories

The baseline computes counts and normalized rates for:

- positive
- negative
- uncertainty
- litigious
- strong modal
- weak modal

## Section Groups

Features are generated separately for:

- full transcript
- prepared remarks
- Q&A
- analyst questions
- management answers

## Feature Storage

Features are written to `model_features` with:

```text
feature_set = lm_dictionary_v1
```

Example feature names:

```text
prepared_remarks.positive_count
prepared_remarks.positive_rate
q_and_a.negative_count
analyst_question.uncertainty_rate
management_answer.weak_modal_count
full_transcript.net_positive_rate
```

## Commands

Compute sentiment features:

```bash
earnings-signal compute-lm-sentiment
```

Use a specific dictionary file:

```bash
earnings-signal compute-lm-sentiment --dictionary data/raw/Loughran-McDonald_MasterDictionary_1993-2025.csv
```

Inspect most positive and most negative events:

```bash
earnings-signal inspect-lm-sentiment --limit 5
```

