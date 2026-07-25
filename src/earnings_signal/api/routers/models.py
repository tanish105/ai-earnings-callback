from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from earnings_signal.api.deps import get_db_path
from earnings_signal.backtest import (
    DEFAULT_TRANSACTION_COST_BPS,
    BacktestComparison,
    BacktestResult,
    compare_backtest_strategies,
    run_signal_backtest,
)
from earnings_signal.modeling import (
    AblationStudyResult,
    WalkForwardResult,
    run_ablation_study,
    run_walk_forward_validation,
)

router = APIRouter()


@router.get("/backtest", response_model=BacktestResult)
def get_backtest(
    model_name: str | None = Query(default=None),
    transaction_cost_bps: float = Query(default=DEFAULT_TRANSACTION_COST_BPS),
    long_only: bool = Query(default=False),
    min_confidence: float = Query(default=0.0, ge=0.0),
    allow_overlap: bool = Query(default=False),
    db_path=Depends(get_db_path),
) -> BacktestResult:
    return run_signal_backtest(
        db_path=db_path,
        model_name=model_name,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=not long_only,
        min_confidence=min_confidence,
        avoid_overlapping_positions=not allow_overlap,
    )


@router.get("/compare", response_model=BacktestComparison)
def get_backtest_comparison(
    model_name: str | None = Query(default=None),
    transaction_cost_bps: float = Query(default=DEFAULT_TRANSACTION_COST_BPS),
    long_only: bool = Query(default=False),
    min_confidence: float = Query(default=0.0, ge=0.0),
    allow_overlap: bool = Query(default=False),
    random_seed: int = Query(default=42),
    stress_remove_top_n: int = Query(default=1, ge=0),
    db_path=Depends(get_db_path),
) -> BacktestComparison:
    return compare_backtest_strategies(
        db_path=db_path,
        model_name=model_name,
        transaction_cost_bps=transaction_cost_bps,
        allow_shorts=not long_only,
        min_confidence=min_confidence,
        avoid_overlapping_positions=not allow_overlap,
        random_seed=random_seed,
        stress_remove_top_n=stress_remove_top_n,
    )


@router.get("/ablation", response_model=AblationStudyResult)
def get_ablation_study(
    model: str = Query(default="logistic", pattern="^(rule|logistic|xgboost)$"),
    train_fraction: float = Query(default=0.7, gt=0.0, lt=1.0),
    db_path=Depends(get_db_path),
) -> AblationStudyResult:
    try:
        return run_ablation_study(db_path=db_path, model_type=model, train_fraction=train_fraction)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/walk-forward", response_model=WalkForwardResult)
def get_walk_forward_validation(
    model: str = Query(default="logistic", pattern="^(rule|logistic|xgboost)$"),
    feature_group: str = Query(default="all", pattern="^(lm|finbert|topics|lm_finbert|all)$"),
    min_train_events: int = Query(default=75, ge=1),
    step_size: int = Query(default=20, ge=1),
    db_path=Depends(get_db_path),
) -> WalkForwardResult:
    try:
        return run_walk_forward_validation(
            db_path=db_path,
            model_type=model,
            feature_group=feature_group,
            min_train_events=min_train_events,
            step_size=step_size,
            write_predictions=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
