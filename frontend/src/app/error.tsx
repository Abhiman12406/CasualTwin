"use client";

import { AlertTriangle, RotateCcw } from "lucide-react";

interface ErrorBoundaryProps {
  error: Error & { digest?: string };
  reset: () => void;
}

export default function AppError({ error, reset }: ErrorBoundaryProps) {
  return (
    <main className="min-h-screen bg-[#141415] text-[#EDEDED] flex items-center justify-center p-6">
      <div
        role="alert"
        className="w-full max-w-md rounded-xl border border-[#2A2A2E] bg-[#1B1B1E] p-6 shadow-xl"
      >
        <div className="flex items-center gap-3 text-[#F87171]">
          <AlertTriangle className="h-5 w-5 shrink-0" aria-hidden="true" />
          <h1 className="text-base font-semibold tracking-tight text-[#EDEDED]">
            Something went wrong
          </h1>
        </div>
        <p className="mt-3 text-sm text-[#A1A1AA]">
          CausalTwin encountered an unexpected UI error. You can retry rendering this view without
          losing persisted backend runs.
        </p>
        {error.digest && (
          <p className="mt-2 font-mono text-xs text-[#71717A]">Error ID: {error.digest}</p>
        )}
        <button
          type="button"
          onClick={reset}
          className="mt-5 inline-flex items-center gap-2 rounded-lg bg-[#38BDF8] px-4 py-2 text-sm font-medium text-[#0B1120] transition-colors hover:bg-[#7DD3FC] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#38BDF8]"
        >
          <RotateCcw className="h-4 w-4" aria-hidden="true" />
          Try again
        </button>
      </div>
    </main>
  );
}
