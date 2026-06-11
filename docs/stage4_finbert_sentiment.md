# Stage 4 FinBERT Sentiment Analysis

Stage 4 adds transformer-based financial sentiment features on top of the cleaned transcript sections from Stage 2.

## Model

Default model:

```text
ProsusAI/finbert
```

The implementation uses Hugging Face `transformers` through a text-classification pipeline. The model is loaded lazily only when the FinBERT command runs.

## Installation

FinBERT dependencies are optional because `torch` and model weights are large.

Install them when you are ready to run real transformer inference:

```bash
pip install -e ".[finbert]"
```

## Command

Compute FinBERT features:

```bash
earnings-signal compute-finbert-sentiment
```

Override the model or batch settings:

```bash
earnings-signal compute-finbert-sentiment --model ProsusAI/finbert --batch-size 16 --max-chunk-words 160
```

Compare FinBERT against the Loughran-McDonald baseline:

```bash
earnings-signal compare-sentiment-baselines --limit 10
```

Show the top positive and negative excerpts for a scored event:

```bash
earnings-signal show-finbert-evidence --ticker AMZN --limit 3
```

For older scores created before `chunk_text` was stored, backfill text from `transcript_sections`:

```bash
earnings-signal show-finbert-evidence --ticker AMZN --limit 3 --backfill-text
```

## Feature Storage

Chunk-level model scores are stored in:

```text
finbert_chunk_scores
```

This table stores:

- section identity
- chunk index
- positive / negative / neutral probabilities
- sentiment score
- word count
- chunk text for explainability

Event-level features are stored in:

```text
model_features
feature_set = finbert_v1
```

## Features

For each section group, the pipeline computes:

- average positive probability
- average negative probability
- average neutral probability
- average sentiment score, defined as `positive - negative`
- sentiment score volatility across chunks
- chunk count
- word count

Section groups:

- full transcript
- prepared remarks
- Q&A
- analyst questions
- management answers

Cross-section features:

- prepared remarks sentiment minus Q&A sentiment
- Q&A negativity minus prepared remarks negativity
- management answer sentiment minus analyst question sentiment

## Notes

Tests use a fake predictor so the normal test suite does not download model weights.

Real FinBERT inference should be run after Stage 2 preprocessing:

```bash
earnings-signal preprocess-transcripts
earnings-signal compute-finbert-sentiment
```

After scoring, use `show-finbert-evidence` to inspect whether the highest-scoring excerpts make intuitive sense.
