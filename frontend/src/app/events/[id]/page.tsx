import Link from "next/link";
import { notFound } from "next/navigation";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { SignalBadge } from "@/components/SignalBadge";
import { ReasonCardView } from "@/components/ReasonCardView";
import { getEvent, getEventExplanation } from "@/lib/api";

function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(2)}%`;
}

export default async function EventDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const [event, explanation] = await Promise.all([getEvent(id), getEventExplanation(id)]);

  if (!event) notFound();

  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col px-4 py-12">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-8">
          <header className="flex flex-col gap-3">
            <Link href="/" className="text-sm text-muted-foreground hover:underline">
              ← Back home
            </Link>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-2xl font-semibold tracking-tight">
                  {event.company_name} ({event.ticker})
                </h1>
                <p className="text-sm text-muted-foreground">
                  Earnings call — {event.earnings_date}
                </p>
              </div>
              <SignalBadge signal={event.signal} />
            </div>
            {explanation && (
              <p className="text-sm text-muted-foreground">
                Confidence: <span className="font-medium">{explanation.confidence_label}</span>
                {" · "}
                {explanation.data_maturity_label}
              </p>
            )}
          </header>

          {event.outcome_label && (
            <section className="rounded-lg border border-border bg-muted/40 p-5">
              <h2 className="text-sm font-semibold tracking-wide text-muted-foreground uppercase">
                Realized outcome
              </h2>
              <p className="mt-2 text-lg">
                3-day abnormal return vs. QQQ:{" "}
                <span className="font-semibold">{formatPercent(event.abnormal_return)}</span>{" "}
                <span className="text-muted-foreground capitalize">
                  ({event.outcome_label})
                </span>
              </p>
            </section>
          )}

          {!event.has_transcript && (
            <p className="text-sm text-muted-foreground">
              No transcript is on file for this event yet.
            </p>
          )}

          {explanation ? (
            <>
              {explanation.tone_shift_notes.length > 0 && (
                <section className="flex flex-col gap-2">
                  <h2 className="font-semibold">Tone shift notes</h2>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
                    {explanation.tone_shift_notes.map((note, idx) => (
                      <li key={idx}>{note}</li>
                    ))}
                  </ul>
                </section>
              )}

              <section className="flex flex-col gap-4">
                <h2 className="font-semibold">Top reasons behind this read</h2>
                {explanation.top_reasons.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No standout reasons were found for this event.
                  </p>
                ) : (
                  <div className="flex flex-col gap-4">
                    {explanation.top_reasons.map((card, idx) => (
                      <ReasonCardView key={idx} card={card} />
                    ))}
                  </div>
                )}
              </section>

              <section className="flex flex-col gap-2">
                <h2 className="font-semibold">Loughran-McDonald word counts</h2>
                <div className="grid grid-cols-2 gap-x-6 gap-y-2 rounded-lg border border-border p-4 text-sm sm:grid-cols-3">
                  {Object.entries(explanation.lm_word_counts).map(([category, count]) => (
                    <div key={category} className="flex items-center justify-between gap-2">
                      <span className="text-muted-foreground capitalize">
                        {category.replaceAll("_", " ")}
                      </span>
                      <span className="font-medium">{count}</span>
                    </div>
                  ))}
                </div>
              </section>

              <p className="rounded-lg border border-border bg-muted/40 p-4 text-xs text-muted-foreground">
                {explanation.disclaimer}
              </p>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">
              No plain-language explanation is available for this event yet — it may still be
              processing, or may not have generated a signal.
            </p>
          )}
        </div>
      </main>
    </>
  );
}
