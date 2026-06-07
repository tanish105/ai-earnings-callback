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

- [ ] Build transcript normalization:
  - remove boilerplate
  - normalize whitespace
  - standardize speaker labels
  - remove obvious legal disclaimers where appropriate
- [ ] Segment transcripts into:
  - prepared remarks
  - Q&A
  - analyst questions
  - management answers
- [ ] Split transcript sections into sentences or chunks.
- [ ] Store cleaned sections separately from raw transcripts.
- [ ] Add quality checks for section splitting.
- [ ] Create a small manually reviewed sample of transcripts.
- [ ] Add tests for transcript parsing edge cases.

### Learning Goals

- [ ] Learn why financial transcripts are noisy.
- [ ] Learn why prepared remarks and Q&A should be treated differently.
- [ ] Learn basic NLP preprocessing tradeoffs.
- [ ] Learn how bad preprocessing can damage downstream model quality.
- [ ] Learn how to validate text-processing logic with real examples.

### Milestone

- [ ] At least 20 transcripts are manually checked for section quality.
- [ ] Prepared remarks and Q&A are correctly separated for most reviewed examples.

---

## Stage 3: Financial Sentiment Baselines

**Goal:** Build simple, explainable sentiment baselines before using heavier ML models.

### Build Tasks

- [ ] Add Loughran-McDonald dictionary scoring.
- [ ] Compute positive, negative, uncertainty, litigious, strong modal, and weak modal word counts.
- [ ] Normalize counts by transcript length.
- [ ] Compute scores separately for:
  - full transcript
  - prepared remarks
  - Q&A
  - analyst questions
  - management answers
- [ ] Create baseline sentiment features.
- [ ] Store all baseline features in the feature table.
- [ ] Add a simple notebook or script to inspect sentiment distributions.

### Learning Goals

- [ ] Learn why general sentiment dictionaries often fail on financial language.
- [ ] Learn what the Loughran-McDonald word lists are.
- [ ] Learn why simple baselines are important before using complex models.
- [ ] Learn feature normalization and why document length matters.

### Milestone

- [ ] Every ingested transcript has dictionary-based financial sentiment features.
- [ ] You can inspect the most positive and most negative calls according to the baseline.

---

## Stage 4: FinBERT Sentiment Analysis

**Goal:** Add domain-specific transformer sentiment analysis for richer text features.

### Build Tasks

- [ ] Load a financial sentiment model such as FinBERT.
- [ ] Run sentiment analysis on transcript chunks.
- [ ] Aggregate FinBERT scores by transcript section.
- [ ] Compute features such as:
  - average positive probability
  - average negative probability
  - average neutral probability
  - Q&A negativity
  - prepared remarks positivity
  - prepared-vs-Q&A sentiment gap
  - sentiment volatility across chunks
- [ ] Save model version and inference timestamp with generated features.
- [ ] Add batching so inference does not become painfully slow.
- [ ] Compare FinBERT output against dictionary sentiment on sample calls.

### Learning Goals

- [ ] Learn how transformer-based NLP inference works.
- [ ] Learn why financial-domain models outperform general sentiment models for this task.
- [ ] Learn batching and performance considerations for ML inference.
- [ ] Learn how to aggregate sentence-level or chunk-level predictions into event-level features.

### Milestone

- [ ] Every transcript has FinBERT-derived sentiment features.
- [ ] You can show transcript excerpts that explain why a call was scored bullish or bearish.

---

## Stage 5: Topic and Keyword Features

**Goal:** Capture what management is talking about, not just whether the language sounds positive or negative.

### Build Tasks

- [ ] Add keyword feature counts for important finance terms:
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
- [ ] Compute keyword counts by transcript section.
- [ ] Add topic extraction with a lightweight approach first.
- [ ] Optionally add BERTopic after the baseline topic features work.
- [ ] Compute sentiment by topic where feasible.
- [ ] Add previous-quarter comparison features:
  - sentiment change
  - keyword frequency change
  - topic emphasis change

### Learning Goals

- [ ] Learn the difference between sentiment and topic modeling.
- [ ] Learn why topic-level sentiment can be more useful than transcript-level sentiment.
- [ ] Learn how unsupervised topic models can be unstable.
- [ ] Learn why simpler keyword features can be strong baselines.

### Milestone

- [ ] Each earnings event has topic or keyword features.
- [ ] You can explain what themes drove a signal for a specific company.

---

## Stage 6: Abnormal Return Target Construction

**Goal:** Build the target variable that determines whether the signal was actually useful.

### Build Tasks

- [ ] Calculate stock return from event close to T+3 close.
- [ ] Calculate market return over the same window.
- [ ] Compute abnormal return:
  - stock return minus market return
- [ ] Optionally compute sector-adjusted abnormal return.
- [ ] Create target labels:
  - bullish if abnormal return is meaningfully positive
  - bearish if abnormal return is meaningfully negative
  - neutral if abnormal return is close to zero
- [ ] Handle weekends, holidays, and missing trading days.
- [ ] Store target construction parameters.
- [ ] Add checks to avoid using future data in model features.

### Learning Goals

- [ ] Learn why abnormal return matters more than raw return.
- [ ] Learn how trading calendars affect financial data.
- [ ] Learn why label definition can change model behavior.
- [ ] Learn how target leakage can accidentally enter financial ML systems.

### Milestone

- [ ] Every historical event has a 3-day abnormal return label where price data is available.
- [ ] You can explain exactly how the target variable is calculated.

---

## Stage 7: Signal Model and Validation

**Goal:** Train models that convert transcript features into bullish, bearish, or neutral signals.

### Build Tasks

- [ ] Create a baseline rule-based signal.
- [ ] Train logistic regression as the first ML model.
- [ ] Train a tree-based model such as XGBoost or LightGBM if useful.
- [ ] Use chronological train/test splits.
- [ ] Add walk-forward validation.
- [ ] Evaluate:
  - directional hit rate
  - precision and recall
  - information coefficient
  - average abnormal return by signal bucket
  - confusion matrix
- [ ] Run ablation studies:
  - dictionary features only
  - FinBERT features only
  - topic features only
  - all features
- [ ] Save trained model artifacts and feature metadata.

### Learning Goals

- [ ] Learn why random train/test splits are dangerous for financial time series.
- [ ] Learn walk-forward validation.
- [ ] Learn how to compare models against baselines.
- [ ] Learn why a model can have decent classification accuracy but poor trading value.
- [ ] Learn how to interpret information coefficient.

### Milestone

- [ ] You have a model that generates bullish, bearish, or neutral signals on unseen historical events.
- [ ] You have baseline comparisons and ablation results.

---

## Stage 8: Backtesting and Portfolio Simulation

**Goal:** Test whether the signal could have produced useful trading behavior under realistic assumptions.

### Build Tasks

- [ ] Convert signals into hypothetical trades.
- [ ] Define position rules:
  - long bullish events
  - short or avoid bearish events
  - skip neutral events
- [ ] Add holding period of 3 trading days.
- [ ] Add simple transaction cost assumptions.
- [ ] Avoid overlapping position mistakes.
- [ ] Compute:
  - cumulative return
  - Sharpe ratio
  - max drawdown
  - win rate
  - average win
  - average loss
  - turnover
- [ ] Compare against random and naive strategies.
- [ ] Stress test by removing top outlier trades.

### Learning Goals

- [ ] Learn the difference between prediction metrics and trading metrics.
- [ ] Learn why transaction costs matter.
- [ ] Learn how outliers can make a weak strategy look strong.
- [ ] Learn the difference between a signal and a portfolio strategy.

### Milestone

- [ ] You can show whether the signal had any historical trading value.
- [ ] You can honestly explain where it worked and where it failed.

---

## Stage 9: User-Submitted Live Analysis Pipeline

**Goal:** Let a user provide a new earnings-call report or transcript and have the system analyze it immediately through the same pipeline used for historical events.

### Build Tasks

- [ ] Build an upload or paste-text workflow for earnings-call reports/transcripts.
- [ ] Let the user enter required event metadata:
  - ticker
  - company name
  - earnings date
  - report or transcript source
- [ ] Validate submitted text and metadata.
- [ ] Save user-submitted events to the database.
- [ ] Ingest the submitted transcript text.
- [ ] Run the same cleaning, feature, and model pipeline used in historical mode.
- [ ] Generate a live signal.
- [ ] Mark the signal as pending outcome.
- [ ] Schedule outcome evaluation after 3 trading days.
- [ ] Add status fields:
  - submitted
  - transcript available
  - processed
  - signal generated
  - waiting for outcome
  - outcome evaluated
  - failed
- [ ] Add error handling and retry logic.
- [ ] Add logs for each pipeline step.

### Learning Goals

- [ ] Learn request-driven ML pipeline design.
- [ ] Learn the difference between historical batch processing and user-triggered live analysis.
- [ ] Learn validation, idempotency, retries, and failure states.
- [ ] Learn why production systems need observability, not just model code.

### Milestone

- [ ] A user-submitted transcript can be processed, scored, and stored without manual backend intervention.
- [ ] The system can show pending submitted signals whose outcomes are not known yet.

---

## Stage 10: Replay Mode

**Goal:** Make the project demoable at any time, even when no company is reporting earnings live.

### Build Tasks

- [ ] Build a replay runner for historical earnings events.
- [ ] Let the user select a company and earnings date.
- [ ] Simulate the event arriving in real time.
- [ ] Stream pipeline progress step by step:
  - event detected
  - transcript ingested
  - transcript cleaned
  - sentiment scored
  - topics extracted
  - signal generated
  - outcome revealed
- [ ] Use the same pipeline functions as the live system.
- [ ] Clearly label replayed events as replay mode.

### Learning Goals

- [ ] Learn how to design demos that are reliable.
- [ ] Learn why replay systems are useful for event-driven products.
- [ ] Learn how to separate real-time processing logic from demo presentation logic.

### Milestone

- [ ] You can demo the full product in under 5 minutes without depending on current market events.

---

## Stage 11: Application and API Layer

**Goal:** Build the working product interface around the research and live pipeline.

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
