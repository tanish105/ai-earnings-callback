import { DISCLAIMER } from "@/lib/disclaimer";

export function DisclaimerBanner() {
  return (
    <div
      role="note"
      aria-label="Disclaimer"
      className="border-b border-border bg-muted px-4 py-3 text-sm text-muted-foreground"
    >
      <p className="mx-auto max-w-3xl text-center leading-relaxed">
        <span className="font-semibold text-foreground">Not financial advice. </span>
        {DISCLAIMER.replace("This is not financial advice. ", "")}
      </p>
    </div>
  );
}
