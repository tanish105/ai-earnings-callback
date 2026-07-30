import type { Metadata } from "next";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { getAblationStudy } from "@/lib/api";
import type { ModelEvaluation } from "@/lib/backtestTypes";

export const metadata: Metadata = {
  title: "Methodology — Earnings Signal",
};

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function formatFeatureGroup(group: string): string {
  return group
    .split("_")
    .map((part) => (part === "lm" ? "LM" : part[0].toUpperCase() + part.slice(1)))
    .join(" + ");
}

export default async function MethodologyPage() {
  const ablation = await getAblationStudy("logistic");
  const evaluations = ablation?.evaluations.filter((e) => !e.skipped_reason) ?? [];
  const skipped = ablation?.evaluations.filter((e) => e.skipped_reason) ?? [];

  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col px-4 py-16">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-10">
          <header className="flex flex-col gap-2 text-center">
            <h1 className="text-3xl font-semibold tracking-tight">Methodology</h1>
            <p className="text-muted-foreground">
              How the signal is built, validated, and where it can go wrong.
            </p>
          </header>

          <section className="flex flex-col gap-3">
            <h2 className="font-semibold">Abnormal return, not raw return</h2>
            <p className="text-sm text-muted-foreground">
              Raw return only says whether a stock went up or down. Abnormal return asks whether it
              out- or under-performed the broad market over the same window — the target this
              project actually optimizes for, since the signal should explain company-specific
              reaction, not a market-wide move every stock shared that day.
            </p>
            <pre className="overflow-x-auto rounded-lg border border-border bg-muted/40 p-3 text-xs">
              abnormal_return = stock_return[T0 close → T+3 close] − QQQ_return[T0 close → T+3 close]
            </pre>
            <p className="text-sm text-muted-foreground">
              A neutral band of ±50 basis points separates &ldquo;bullish&rdquo; and
              &ldquo;bearish&rdquo; outcomes from noise-level moves.
            </p>
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="font-semibold">Chronological walk-forward validation</h2>
            <p className="text-sm text-muted-foreground">
              Models are trained and evaluated on strictly time-ordered splits — never a random
              train/test split. A random split can leak future language patterns and market
              regimes backward into training, which would make backtest results look better than a
              live deployment could ever achieve. Each walk-forward fold trains only on events that
              happened before the events it&apos;s tested on.
            </p>
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="font-semibold">Leakage prevention</h2>
            <p className="text-sm text-muted-foreground">
              Feature computation never reads data beyond the transcript-available timestamp. That
              rules out using future prices as inputs, post-event analyst commentary, or thresholds
              tuned against the final test period.
            </p>
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="font-semibold">Backtest assumptions</h2>
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
              <li>Transaction costs are applied per trade (basis points, configurable).</li>
              <li>Overlapping positions are avoided by default — one open position at a time.</li>
              <li>
                A &ldquo;stress&rdquo; variant removes the single best-performing trade to check
                whether results depend on one outlier.
              </li>
              <li>
                Baselines (random signal, naive always-long) are run under identical cost
                assumptions for a fair comparison.
              </li>
            </ul>
          </section>

          <section className="flex flex-col gap-3">
            <h2 className="font-semibold">Known bias risks</h2>
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
              <li>Survivorship bias from using today&apos;s Nasdaq-100 constituents.</li>
              <li>Transcript availability bias — not every event has a usable source transcript.</li>
              <li>Small-sample overfitting risk with many engineered features.</li>
              <li>Outlier-driven backtest results on a still-growing event count.</li>
            </ul>
          </section>

          <section className="flex flex-col gap-4">
            <h2 className="font-semibold">Ablation study — logistic regression</h2>
            <p className="text-sm text-muted-foreground">
              Comparing the trained model across feature-group combinations shows which inputs
              (dictionary sentiment, FinBERT, topic keywords) actually contribute, rather than
              assuming more features are automatically better.
            </p>
            {evaluations.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                Not enough labeled events exist yet to run the ablation study. The rule-based
                signal remains primary until this is unblocked by a larger dataset.
              </p>
            ) : (
              <div className="overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[560px] text-sm">
                  <thead className="border-b border-border bg-muted/40 text-left">
                    <tr>
                      <th className="px-3 py-2 font-medium">Feature group</th>
                      <th className="px-3 py-2 font-medium">Test N</th>
                      <th className="px-3 py-2 font-medium">Accuracy</th>
                      <th className="px-3 py-2 font-medium">Macro F1</th>
                      <th className="px-3 py-2 font-medium">IC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evaluations.map((row: ModelEvaluation) => (
                      <tr key={row.feature_group} className="border-b border-border last:border-0">
                        <td className="px-3 py-2">{formatFeatureGroup(row.feature_group)}</td>
                        <td className="px-3 py-2">{row.test_event_count}</td>
                        <td className="px-3 py-2">{formatPercent(row.accuracy)}</td>
                        <td className="px-3 py-2">{row.macro_f1.toFixed(2)}</td>
                        <td className="px-3 py-2">
                          {row.information_coefficient?.toFixed(2) ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {skipped.length > 0 && (
              <p className="text-xs text-muted-foreground">
                {skipped.length} feature group{skipped.length === 1 ? "" : "s"} skipped: not
                enough events with that feature set yet.
              </p>
            )}
          </section>

          <p className="rounded-lg border border-border bg-muted/40 p-4 text-xs text-muted-foreground">
            Small-sample caveat: this dataset currently covers a few dozen to a few hundred
            earnings events. Metrics above should be read as directional, not as a reliable
            estimate of live performance — the rule-based signal stays primary in the product
            until a trained model beats it across multiple consecutive walk-forward folds.
          </p>
        </div>
      </main>
    </>
  );
}
