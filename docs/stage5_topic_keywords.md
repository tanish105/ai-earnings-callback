# Stage 5 Topic and Keyword Features

Stage 5 adds deterministic topic and keyword features so the system can capture what management and analysts are talking about, not just whether the tone is positive or negative.

## Approach

The v1 implementation uses a lightweight finance topic taxonomy instead of BERTopic.

This is intentional:

- deterministic features are easier to debug,
- keyword counts are strong baselines,
- the feature names are easy to explain in interviews,
- BERTopic/KeyBERT can be added later after baseline topic features are useful.

BERTopic and KeyBERT remain future enhancements. Their official docs describe transformer/embedding-based topic or keyword extraction, but those methods add heavier dependencies and more instability than we need for the first signal model.

## Topics

Current topic groups:

- guidance
- headwinds
- demand
- pricing
- margins
- inventory
- restructuring
- AI
- macro

Each topic maps to a small set of related keywords or phrases.

## Feature Storage

Keyword hit rows are stored in:

```text
keyword_topic_hits
```

Event-level features are stored in:

```text
model_features
feature_set = keyword_topics_v1
```

Example feature names:

```text
full_transcript.ai.count
full_transcript.ai.rate
full_transcript.ai.share
q_and_a.margins.rate
management_answer.guidance.mentioned
full_transcript.ai.finbert_sentiment_mean
previous_quarter.ai.keyword_rate_delta
previous_quarter.ai.emphasis_share_delta
previous_quarter.ai.sentiment_delta
```

## Commands

Compute features:

```bash
earnings-signal compute-topic-keywords
```

Inspect top events for a topic:

```bash
earnings-signal inspect-topic-features --topic ai --limit 5
```

Inspect a topic within a section:

```bash
earnings-signal inspect-topic-features --topic margins --section q_and_a --limit 5
```

## Sentiment by Topic

If FinBERT chunk scores are available and `chunk_text` is populated, Stage 5 computes topic-level FinBERT sentiment by finding chunks that mention each topic and averaging their FinBERT sentiment scores.

If FinBERT has not been run yet, topic sentiment features are still created with zero values so downstream model code has a stable feature surface.

