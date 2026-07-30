import type { Metadata } from "next";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { SubmissionForm } from "@/components/SubmissionForm";

export const metadata: Metadata = {
  title: "Submit a transcript — Earnings Signal",
};

export default function SubmitPage() {
  return (
    <>
      <DisclaimerBanner />
      <main className="flex flex-1 flex-col px-4 py-16">
        <div className="mx-auto mb-10 flex w-full max-w-xl flex-col gap-2 text-center">
          <h1 className="text-3xl font-semibold tracking-tight">Submit a transcript</h1>
          <p className="text-muted-foreground">
            Paste an earnings-call transcript and we&apos;ll run it through the full pipeline —
            sentiment, topics, and a plain-language explanation.
          </p>
        </div>
        <SubmissionForm />
      </main>
    </>
  );
}
