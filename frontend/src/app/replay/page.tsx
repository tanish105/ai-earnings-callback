import type { Metadata } from "next";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { ReplayRunner } from "@/components/ReplayRunner";
import { getReplayCandidates } from "@/lib/api";

export const metadata: Metadata = {
  title: "Replay mode — Earnings Signal",
};

export default async function ReplayPage() {
  const candidates = await getReplayCandidates();

  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col px-4 py-16">
        <div className="mx-auto mb-10 flex w-full max-w-2xl flex-col gap-2 text-center">
          <h1 className="text-3xl font-semibold tracking-tight">Replay mode</h1>
          <p className="text-muted-foreground">
            Pick a historical earnings call and watch the full pipeline run step by step — the
            same way it would for a live submission — then see whether the signal it produced
            matched what actually happened.
          </p>
        </div>
        <div className="mx-auto w-full max-w-2xl">
          <ReplayRunner candidates={candidates} />
        </div>
      </main>
    </>
  );
}
