import type { Metadata } from "next";
import Link from "next/link";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { CumulativeReturnChart } from "@/components/CumulativeReturnChart";
import { StrategyComparisonChart } from "@/components/StrategyComparisonChart";
import { getBacktestComparison } from "@/lib/api";
import type { BacktestMetrics } from "@/lib/backtestTypes";

export const metadata: Metadata = {
  title: "Backtest dashboard — Earnings Signal",
};

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function MetricStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col items-center gap-1 rounded-lg border border-border p-4">
      <span className="text-xl font-semibold">{value}</span>
      <span className="text-xs text-muted-foreground">{label}</span>
    </div>
  );
}

export default async function BacktestPage() {
  const comparison = await getBacktestComparison();

  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col px-4 py-16">
        <div className="mx-auto flex w-full max-w-4xl flex-col gap-10">
          <header className="flex flex-col gap-2 text-center">
            <h1 className="text-3xl font-semibold tracking-tight">Historical performance</h1>
            <p className="text-muted-foreground">
              A simulated long/short portfolio built from generated signals, with transaction
              costs, compared against random and naive baselines.
            </p>
          </header>

          {!comparison ? (
            <p className="text-center text-sm text-muted-foreground">
              Backtest results aren&apos;t available yet — the research dataset is still being
              grown. Check back once more labeled events exist.
            </p>
          ) : (
            <>
              <section className="flex flex-col gap-4">
                <h2 className="font-semibold">Signal strategy metrics</h2>
                <MetricsGrid metrics={comparison.signal_strategy.metrics} />
              </section>

              <section className="flex flex-col gap-4">
                <h2 className="font-semibold">Cumulative return</h2>
                <div className="rounded-lg border border-border p-6">
                  <CumulativeReturnChart periodReturns={comparison.signal_strategy.period_returns} />
                </div>
              </section>

              <section className="flex flex-col gap-4">
                <h2 className="font-semibold">Strategy comparison</h2>
                <div className="rounded-lg border border-border p-6">
                  <StrategyComparisonChart
                    bars={[
                      {
                        label: "Signal",
                        value: comparison.signal_strategy.metrics.cumulative_return,
                        color: "#2563eb",
                      },
                      {
                        label: "Random",
                        value: comparison.random_strategy.metrics.cumulative_return,
                        color: "#64748b",
                      },
                      {
                        label: "Naive long",
                        value: comparison.naive_long_strategy.metrics.cumulative_return,
                        color: "#f59e0b",
                      },
                      {
                        label: "Stress (top removed)",
                        value: comparison.stress_without_top_outliers.metrics.cumulative_return,
                        color: "#e11d48",
                      },
                    ]}
                  />
                </div>
                <p className="text-xs text-muted-foreground">
                  &ldquo;Stress&rdquo; removes the single best-performing trade to check whether
                  results depend on one outlier.
                </p>
              </section>

              <p className="rounded-lg border border-border bg-muted/40 p-4 text-center text-xs text-muted-foreground">
                Backtested research performance, not a live track record. Past results don&apos;t
                predict future returns. See the{" "}
                <Link href="/methodology" className="underline underline-offset-2">
                  methodology page
                </Link>{" "}
                for validation details and sample-size caveats.
              </p>
            </>
          )}
        </div>
      </main>
    </>
  );
}

function MetricsGrid({ metrics }: { metrics: BacktestMetrics }) {
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      <MetricStat label="Win rate" value={formatPercent(metrics.win_rate)} />
      <MetricStat label="Cumulative return" value={formatPercent(metrics.cumulative_return)} />
      <MetricStat label="Sharpe ratio" value={metrics.sharpe_ratio?.toFixed(2) ?? "—"} />
      <MetricStat label="Max drawdown" value={formatPercent(metrics.max_drawdown)} />
      <MetricStat label="Trades" value={String(metrics.trade_count)} />
      <MetricStat label="Skipped" value={String(metrics.skipped_count)} />
      <MetricStat label="Avg win" value={formatPercent(metrics.average_win)} />
      <MetricStat label="Avg loss" value={formatPercent(metrics.average_loss)} />
    </div>
  );
}
