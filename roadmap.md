# AI Earnings Call Signal System Roadmap

## Project Goal

Build a live, event-driven AI system that monitors earnings-call disclosures, ingests new transcripts, analyzes management tone and topics, generates a bullish / bearish / neutral trade signal, and later evaluates whether the signal predicted 3-day abnormal stock movement.

The final demo should show both:

- A live analysis workflow where the user uploads or pastes an earnings-call report/transcript and the system processes it immediately.
- A replay mode that lets recruiters see the full system working even when no company is reporting earnings live.

---

## Stage 0: Project Setup and Research Foundation

**Goal:** Set up the technical foundation and understand the financial methodology before building models.

### Build Tasks

- [x] Create the initial repository structure.
- [x] Set up Python environment and dependency management.
- [x] Add basic project configuration: `.gitignore`, formatter, linter, test framework.
- [x] Decide the first ticker universe: Nasdaq-100.
- [x] Create a simple project README with the project objective and planned architecture.
- [x] Research transcript sources and choose the v1 ingestion source: user-supplied CSV/manual transcript exports first, app paste/upload later.
- [x] Research historical price data sources and choose the v1 provider: yfinance.
- [x] Define the first version of the event schema:
  - ticker
  - company name
  - earnings date
  - transcript source
  - transcript availability timestamp
  - price reaction window

### Learning Goals

- [x] Learn what earnings calls are and why they may contain market-moving information.
- [x] Learn the difference between raw return and abnormal return.
- [x] Learn why leakage, survivorship bias, and unrealistic backtests can invalidate a trading ML project.
- [x] Learn basic event-study methodology.
- [x] Learn the difference between a research project, a dashboard, and a live event-driven system.

### Milestone

- [x] You can clearly explain the project in under 60 seconds.
- [x] You have a documented ticker universe, data source plan, and target variable definition.

---

## Stage 1: Historical Data Ingestion

**Goal:** Build the offline data pipeline needed for model development and backtesting.

### Build Tasks

- [x] Create a local database using SQLite or DuckDB.
- [x] Create tables or files for:
  - companies
  - earnings events
  - transcripts
  - price history
  - model features
  - signal outputs
  - realized outcomes
- [x] Build a script to fetch historical price data.
- [x] Build a script to ingest historical earnings-call transcripts.
- [x] Store raw transcripts before cleaning them.
- [x] Store metadata for each transcript source.
- [x] Add logging for ingestion success and failure.
- [ ] Add retry handling for temporary API or network failures.
- [x] Add data validation checks:
  - transcript exists
  - ticker exists
  - price data exists around event date
  - event date is valid

### Learning Goals

- [x] Learn how financial data APIs structure historical price data.
- [x] Learn the limitations of free data sources.
- [x] Learn why raw source data should be preserved.
- [x] Learn how to design a simple reproducible data pipeline.
- [x] Learn how to separate raw data, processed data, features, and model outputs.

### Milestone

- [ ] You can ingest at least 100 historical earnings events with matching transcripts and price data.
- [x] You can rerun ingestion without duplicating records.

---

## Stage 2: Transcript Cleaning and Segmentation

**Goal:** Turn messy transcript text into structured sections that can be analyzed reliably.

### Build Tasks

- [x] Build transcript normalization:
  - remove boilerplate
  - normalize whitespace
  - standardize speaker labels
  - remove obvious legal disclaimers where appropriate
- [x] Segment transcripts into:
  - prepared remarks
  - Q&A
  - analyst questions
  - management answers
- [x] Split transcript sections into sentences or chunks.
- [x] Store cleaned sections separately from raw transcripts.
- [x] Add quality checks for section splitting.
- [x] Create a small manually reviewed sample of transcripts.
- [x] Add tests for transcript parsing edge cases.

### Learning Goals

- [x] Learn why financial transcripts are noisy.
- [x] Learn why prepared remarks and Q&A should be treated differently.
- [x] Learn basic NLP preprocessing tradeoffs.
- [x] Learn how bad preprocessing can damage downstream model quality.
- [x] Learn how to validate text-processing logic with real examples.

### Milestone

- [x] At least 20 transcripts are manually checked for section quality.
- [x] Prepared remarks and Q&A are correctly separated for reviewed examples.

---

## Stage 3: Financial Sentiment Baselines

**Goal:** Build simple, explainable sentiment baselines before using heavier ML models.

### Build Tasks

- [x] Add Loughran-McDonald dictionary scoring.
- [x] Compute positive, negative, uncertainty, litigious, strong modal, and weak modal word counts.
- [x] Normalize counts by transcript length.
- [x] Compute scores separately for:
  - full transcript
  - prepared remarks
  - Q&A
  - analyst questions
  - management answers
- [x] Create baseline sentiment features.
- [x] Store all baseline features in the feature table.
- [x] Add a simple notebook or script to inspect sentiment distributions.

### Learning Goals

- [x] Learn why general sentiment dictionaries often fail on financial language.
- [x] Learn what the Loughran-McDonald word lists are.
- [x] Learn why simple baselines are important before using complex models.
- [x] Learn feature normalization and why document length matters.

### Milestone

- [x] Every ingested transcript has dictionary-based financial sentiment features.
- [x] You can inspect the most positive and most negative calls according to the baseline.

---

## Stage 4: FinBERT Sentiment Analysis

**Goal:** Add domain-specific transformer sentiment analysis for richer text features.

### Build Tasks

- [x] Load a financial sentiment model such as FinBERT.
- [x] Run sentiment analysis on transcript chunks.
- [x] Aggregate FinBERT scores by transcript section.
- [x] Compute features such as:
  - average positive probability
  - average negative probability
  - average neutral probability
  - Q&A negativity
  - prepared remarks positivity
  - prepared-vs-Q&A sentiment gap
  - sentiment volatility across chunks
- [x] Save model version and inference timestamp with generated features.
- [x] Add batching so inference does not become painfully slow.
- [x] Compare FinBERT output against dictionary sentiment on sample calls.

### Learning Goals

- [x] Learn how transformer-based NLP inference works.
- [x] Learn why financial-domain models outperform general sentiment models for this task.
- [x] Learn batching and performance considerations for ML inference.
- [x] Learn how to aggregate sentence-level or chunk-level predictions into event-level features.

### Milestone

- [x] Every transcript has FinBERT-derived sentiment features.
- [x] You can show transcript excerpts that explain why a call was scored bullish or bearish.

---

## Stage 5: Topic and Keyword Features

**Goal:** Capture what management is talking about, not just whether the language sounds positive or negative.

### Build Tasks

- [x] Add keyword feature counts for important finance terms:
  - guidance
  - headwinds
  - demand
  - pricing
  - margins
  - inventory
  - restructuring
  - cost pressure
  - AI
  - macro
- [x] Compute keyword counts by transcript section.
- [x] Add topic extraction with a lightweight approach first.
- [x] Defer BERTopic until after the MVP so the first version keeps stable, explainable topic features.
- [x] Compute sentiment by topic where feasible.
- [x] Add previous-quarter comparison features:
  - sentiment change
  - keyword frequency change
  - topic emphasis change

### Learning Goals

- [x] Learn the difference between sentiment and topic modeling.
- [x] Learn why topic-level sentiment can be more useful than transcript-level sentiment.
- [x] Learn how unsupervised topic models can be unstable.
- [x] Learn why simpler keyword features can be strong baselines.

### Milestone

- [x] Each earnings event has topic or keyword features.
- [x] You can explain what themes drove a signal for a specific company.

### Post-MVP Enhancement: BERTopic Research Layer

- [ ] Add BERTopic after the MVP is working end to end.
- [ ] Use BERTopic to discover emerging themes that were not manually defined in the keyword taxonomy.
- [ ] Compare BERTopic-discovered topics against the existing deterministic keyword topics.
- [ ] Measure whether BERTopic features improve model performance in an ablation study:
  - baseline sentiment features only
  - baseline sentiment + keyword topic features
  - baseline sentiment + keyword topic features + BERTopic features
- [ ] Freeze and version BERTopic topic mappings before using them in backtests, so topic meanings do not shift across runs.
- [ ] Document whether BERTopic added predictive value or mainly served as an exploratory analysis tool.

**Why this comes later:** the MVP needs stable finance-specific features that are easy to explain and safe to backtest. BERTopic is more technically impressive, but because it discovers topics dynamically, it can be noisier and less stable until we have enough historical transcripts and a full validation pipeline.

---

## Stage 6: Abnormal Return Target Construction

**Goal:** Build the target variable that determines whether the signal was actually useful.

### Build Tasks

- [x] Calculate stock return from event close to T+3 close.
- [x] Calculate market return over the same window.
- [x] Compute abnormal return:
  - stock return minus market return
- [ ] Optionally compute sector-adjusted abnormal return.
- [x] Create target labels:
  - bullish if abnormal return is meaningfully positive
  - bearish if abnormal return is meaningfully negative
  - neutral if abnormal return is close to zero
- [x] Handle weekends, holidays, and missing trading days.
- [x] Store target construction parameters.
- [x] Add checks to avoid using future data in model features.

### Learning Goals

- [x] Learn why abnormal return matters more than raw return.
- [x] Learn how trading calendars affect financial data.
- [x] Learn why label definition can change model behavior.
- [x] Learn how target leakage can accidentally enter financial ML systems.

### Milestone

- [x] Every historical event has a 3-day abnormal return label where price data is available.
- [x] You can explain exactly how the target variable is calculated.

---

## Stage 7: Signal Model and Validation

**Goal:** Train models that convert transcript features into bullish, bearish, or neutral signals.

### Build Tasks

- [x] Create a baseline rule-based signal.
- [x] Train logistic regression as the first ML model.
- [x] Train a tree-based model such as XGBoost or LightGBM if useful.
- [x] Use chronological train/test splits.
- [x] Add walk-forward validation.
  - minimum training events: 75
  - step size: 20
  - retraining style: fixed event count
- [x] Evaluate:
  - directional hit rate
  - precision and recall
  - information coefficient
  - average abnormal return by signal bucket
  - confusion matrix
- [x] Run ablation studies:
  - dictionary features only
  - FinBERT features only
  - topic features only
  - all features
- [x] Save trained model artifacts and feature metadata.

### Learning Goals

- [x] Learn why random train/test splits are dangerous for financial time series.
- [x] Learn walk-forward validation.
- [x] Learn how to compare models against baselines.
- [x] Learn why a model can have decent classification accuracy but poor trading value.
- [x] Learn how to interpret information coefficient.

### Milestone

- [x] You have a model that generates bullish, bearish, or neutral signals on unseen historical events.
- [x] You have baseline comparisons and ablation results.

---

## Stage 8: Backtesting and Portfolio Simulation

**Goal:** Test whether the signal could have produced useful trading behavior under realistic assumptions.

### Build Tasks

- [x] Convert signals into hypothetical trades.
- [x] Define position rules:
  - long bullish events
  - short or avoid bearish events
  - skip neutral events
- [x] Add holding period of 3 trading days.
- [x] Add simple transaction cost assumptions.
- [x] Avoid overlapping position mistakes.
- [x] Compute:
  - cumulative return
  - Sharpe ratio
  - max drawdown
  - win rate
  - average win
  - average loss
  - turnover
- [x] Compare against random and naive strategies.
- [x] Stress test by removing top outlier trades.

### Learning Goals

- [x] Learn the difference between prediction metrics and trading metrics.
- [x] Learn why transaction costs matter.
- [x] Learn how outliers can make a weak strategy look strong.
- [x] Learn the difference between a signal and a portfolio strategy.

### Milestone

- [x] You can show whether the signal had any historical trading value.
- [x] You can honestly explain where it worked and where it failed.

---

## Stage 9: User-Submitted Live Analysis Pipeline

**Goal:** Let a user provide a new earnings-call report or transcript and have the system analyze it immediately through the same pipeline used for historical events.

### Build Tasks

- [x] Build an upload or paste-text workflow for earnings-call reports/transcripts.
- [x] Let the user enter required event metadata:
  - ticker
  - company name
  - earnings date
  - report or transcript source
- [x] Validate submitted text and metadata.
- [x] Save user-submitted events to the database.
- [x] Ingest the submitted transcript text.
- [x] Run the same cleaning, feature, and model pipeline used in historical mode.
- [x] Generate a live signal.
- [x] Mark the signal as pending outcome.
- [x] Schedule outcome evaluation after 3 trading days.
- [x] Add status fields:
  - submitted
  - transcript available
  - processed
  - signal generated
  - waiting for outcome
  - outcome evaluated
  - failed
- [ ] Add retry handling for transient live-pipeline failures.
- [x] Add error handling for live-pipeline failures.
- [x] Add logs for each pipeline step.

### Learning Goals

- [x] Learn request-driven ML pipeline design.
- [x] Learn the difference between historical batch processing and user-triggered live analysis.
- [x] Learn validation, idempotency, retries, and failure states.
- [x] Learn why production systems need observability, not just model code.

### Milestone

- [x] A user-submitted transcript can be processed, scored, and stored without manual backend intervention.
- [x] The system can show pending submitted signals whose outcomes are not known yet.

---

## Stage 10: Replay Mode

**Goal:** Make the project demoable at any time, even when no company is reporting earnings live.

### Build Tasks

- [x] Build a replay runner for historical earnings events.
- [x] Let the user select a company and earnings date.
- [x] Simulate the event arriving in real time.
- [x] Stream pipeline progress step by step:
  - event detected
  - transcript ingested
  - transcript cleaned
  - sentiment scored
  - topics extracted
  - signal generated
  - outcome revealed
- [x] Use the same pipeline functions as the live system.
- [x] Clearly label replayed events as replay mode.

### Learning Goals

- [x] Learn how to design demos that are reliable.
- [x] Learn why replay systems are useful for event-driven products.
- [x] Learn how to separate real-time processing logic from demo presentation logic.

### Milestone

- [x] You can demo the full product in under 5 minutes without depending on current market events.

---

## Stage 11: Application and API Layer

**Goal:** Build the working product interface around the research and live pipeline.

**Detailed working PRD for Stages 11-13 (with concrete design decisions, function signatures, and
known bugs to fix first):** `docs/PRD.md`

### Build Tasks

- [ ] Create a backend API for:
  - events
  - transcripts
  - signals
  - backtest results
  - replay runs
  - pipeline status
- [ ] Create a frontend app with pages for:
  - live analysis submission
  - event detail
  - transcript evidence
  - model explanation
  - replay mode
  - historical performance
- [ ] Show signal output clearly:
  - bullish
  - bearish
  - neutral
  - confidence score
  - top supporting evidence
- [ ] Show pending and completed outcomes.
- [ ] Add charts for abnormal return and historical signal performance.
- [ ] Add loading, failure, and empty states.

### Learning Goals

- [ ] Learn how to turn an ML pipeline into a usable product.
- [ ] Learn API design for model outputs and financial events.
- [ ] Learn frontend design for analytical tools.
- [ ] Learn how to communicate uncertainty in a model-driven UI.

### Milestone

- [ ] A recruiter can open the app, submit or paste a transcript, run a replay, inspect a signal, and understand the outcome.

---

## Stage 12: Explainability and Recruiter-Ready Polish

**Goal:** Make the project easy to understand, inspect, and discuss in interviews.

### Build Tasks

- [ ] Add model explanation for each signal.
- [ ] Show top transcript excerpts behind the score.
- [ ] Show section-level sentiment:
  - prepared remarks
  - Q&A
  - analyst questions
  - management answers
- [ ] Show feature importance or SHAP-style explanation if available.
- [ ] Add an ablation study page or report.
- [ ] Add a methodology page explaining:
  - abnormal returns
  - walk-forward validation
  - leakage prevention
  - backtest assumptions
- [ ] Write final README.
- [ ] Add architecture diagram.
- [ ] Add short demo script.
- [ ] Add resume bullets.

### Learning Goals

- [ ] Learn how to explain technical projects to recruiters.
- [ ] Learn how to present negative or mixed model results honestly.
- [ ] Learn how to make a project credible even if the model does not produce strong alpha.
- [ ] Learn how to turn technical work into a portfolio story.

### Milestone

- [ ] The project has a polished demo, README, architecture diagram, and clear resume description.

---

## Stage 13: Deployment and Operations

**Goal:** Deploy the project so the live monitor and demo app can run outside your laptop.

### Build Tasks

- [ ] Containerize the backend service.
- [ ] Containerize or deploy the frontend.
- [ ] Set up environment variables for API keys and configuration.
- [ ] Deploy the database or use a managed lightweight database.
- [ ] Deploy the live submission and analysis workflow.
- [ ] Add CI checks for tests and linting.
- [ ] Add basic monitoring:
  - submission success
  - submission failure
  - latest processed submission
  - model inference errors
- [ ] Add a disclaimer that this is a research project, not financial advice.

### Learning Goals

- [ ] Learn practical deployment for data and ML applications.
- [ ] Learn secrets management.
- [ ] Learn production handling for user-triggered ML jobs.
- [ ] Learn basic observability and operational reliability.

### Milestone

- [ ] The live submission workflow runs in the cloud.
- [ ] The frontend demo is accessible through a public or shareable URL.

---

## Final Demo Checklist

- [ ] Live analysis submission page works.
- [ ] Replay mode works.
- [ ] A pasted or uploaded transcript can be analyzed end to end.
- [ ] At least one historical event can be replayed end to end.
- [ ] A generated signal includes evidence and confidence.
- [ ] A completed event shows realized 3-day abnormal return.
- [ ] Backtest results are available.
- [ ] Baseline comparison is available.
- [ ] Methodology is explained clearly.
- [ ] README is polished.
- [ ] Resume bullets are ready.
- [ ] Demo can be completed in under 5 minutes.

---

## Interview Talking Points

- [ ] Explain why abnormal return is more meaningful than raw return.
- [ ] Explain how you avoided look-ahead bias.
- [ ] Explain why you used walk-forward validation.
- [ ] Explain why prepared remarks and Q&A were modeled separately.
- [ ] Explain what FinBERT adds over a general sentiment model.
- [ ] Explain whether the model actually found signal.
- [ ] Explain what failed or produced weak results.
- [ ] Explain how the user-submitted live pipeline differs from the historical backtest.
- [ ] Explain how replay mode makes the demo reliable.

---

## Definition of Done

The project is complete when a recruiter can:

- [ ] Open the deployed app.
- [ ] Submit or paste an earnings-call report/transcript.
- [ ] Run a replay of a historical earnings call.
- [ ] Watch the system generate a bullish, bearish, or neutral signal.
- [ ] Inspect the transcript evidence behind the signal.
- [ ] See whether the signal predicted 3-day abnormal return.
- [ ] Understand the methodology without reading the code.
- [ ] View the GitHub repository and see clean, documented, tested work.
