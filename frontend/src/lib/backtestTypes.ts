// Mirrors src/earnings_signal/backtest.py + modeling.py dataclasses.

export interface BacktestMetrics {
  trade_count: number;
  skipped_count: number;
  cumulative_return: number;
  sharpe_ratio: number | null;
  max_drawdown: number;
  win_rate: number;
  average_win: number | null;
  average_loss: number | null;
  average_trade_return: number | null;
  turnover: number;
  average_abnormal_return: number | null;
}

export interface BacktestTrade {
  event_id: string;
  ticker: string;
  earnings_date: string;
  entry_date: string;
  exit_date: string;
  signal: string;
  side: number;
  confidence: number | null;
  stock_return: number;
  abnormal_return: number;
  transaction_cost: number;
  trade_return: number;
  skipped_reason: string | null;
}

export interface PeriodReturn {
  period_date: string;
  period_return: number;
  trade_count: number;
}

export interface BacktestResult {
  model_name: string;
  strategy_name: string;
  transaction_cost_bps: number;
  allow_shorts: boolean;
  metrics: BacktestMetrics;
  trades: BacktestTrade[];
  period_returns: PeriodReturn[];
}

export interface BacktestComparison {
  signal_strategy: BacktestResult;
  random_strategy: BacktestResult;
  naive_long_strategy: BacktestResult;
  stress_without_top_outliers: BacktestResult;
}

export interface ModelEvaluation {
  model_name: string;
  feature_group: string;
  train_event_count: number;
  test_event_count: number;
  feature_count: number;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  information_coefficient: number | null;
  average_abnormal_return_by_signal: Record<string, number>;
  confusion_matrix: Record<string, Record<string, number>>;
  skipped_reason: string | null;
}

export interface AblationStudyResult {
  evaluations: ModelEvaluation[];
}
