import Link from "next/link";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { getBacktestSummary } from "@/lib/api";

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

const BENEFITS = [
  {
    title: "Plain-language reasoning",
    description:
      "Every signal comes with ranked reason cards in everyday language, not just a bullish/bearish label.",
  },
  {
    title: "Quoted evidence",
    description:
      "Each reason links back to the actual transcript excerpt it's drawn from, so you can check the source yourself.",
  },
  {
    title: "Honest about uncertainty",
    description:
      "Confidence is shown as Low/Moderate/High, not a false-precision number, and disagreement between signals is called out explicitly.",
  },
];

export default async function Home() {
  const backtest = await getBacktestSummary();
  const metrics = backtest?.metrics;

  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col">
        <section className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center gap-6 px-4 py-20 text-center">
          <h1 className="text-4xl font-semibold tracking-tight text-balance sm:text-5xl">
            Earnings-call sentiment, explained in plain language
          </h1>
          <p className="max-w-xl text-lg text-muted-foreground text-balance">
            Earnings Signal reads earnings-call transcripts, compares the language to what
            historically happened afterward, and shows you the evidence behind every read —
            built for retail investors, not analysts.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-4 pt-2">
            <Link
              href="/submit"
              className="rounded-lg bg-accent px-6 py-3 font-semibold text-white transition-colors hover:opacity-90"
            >
              Submit a transcript
            </Link>
            <Link
              href="/replay"
              className="rounded-lg border-2 border-primary px-6 py-3 font-semibold text-primary transition-colors hover:bg-primary hover:text-on-primary"
            >
              Watch a replay demo
            </Link>
          </div>
        </section>

        <section className="border-t border-border bg-muted/40 px-4 py-16">
          <div className="mx-auto max-w-4xl">
            <h2 className="text-center text-sm font-semibold tracking-wide text-muted-foreground uppercase">
              Backtested research performance
            </h2>
            {metrics ? (
              <div className="mt-6 grid grid-cols-2 gap-6 sm:grid-cols-4">
                <Stat label="Win rate" value={formatPercent(metrics.win_rate)} />
                <Stat
                  label="Cumulative return"
                  value={formatPercent(metrics.cumulative_return)}
                />
                <Stat
                  label="Sharpe ratio"
                  value={metrics.sharpe_ratio?.toFixed(2) ?? "—"}
                />
                <Stat label="Trades" value={String(metrics.trade_count)} />
              </div>
            ) : (
              <p className="mt-6 text-center text-sm text-muted-foreground">
                Backtest data isn&apos;t available yet — the research dataset is still being
                grown. Check the{" "}
                <Link href="/backtest" className="underline underline-offset-2">
                  Backtest Dashboard
                </Link>{" "}
                once it exists.
              </p>
            )}
            <p className="mt-4 text-center text-xs text-muted-foreground">
              Backtested research performance, not a live track record. Past results don&apos;t
              predict future returns.
            </p>
          </div>
        </section>

        <section className="px-4 py-16">
          <div className="mx-auto grid max-w-4xl gap-8 sm:grid-cols-3">
            {BENEFITS.map((benefit) => (
              <div key={benefit.title} className="flex flex-col gap-2">
                <h3 className="font-semibold">{benefit.title}</h3>
                <p className="text-sm text-muted-foreground">{benefit.description}</p>
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer className="border-t border-border px-4 py-8 text-center text-sm text-muted-foreground">
        Earnings Signal is a research/portfolio project, not an investment product.
      </footer>
    </>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col items-center gap-1">
      <span className="text-2xl font-semibold text-foreground">{value}</span>
      <span className="text-xs text-muted-foreground">{label}</span>
    </div>
  );
}
