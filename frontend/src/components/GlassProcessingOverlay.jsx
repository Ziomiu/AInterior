import { LuSparkles, LuX } from "react-icons/lu";

export default function GlassProcessingOverlay({
  stage = "Processing",
  engineLabel = "",
  elapsed = 0,
  onCancel,
}) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="absolute inset-0 z-20 flex items-center justify-center overflow-hidden bg-surface/30 backdrop-blur-md transition-opacity duration-300"
    >
      {/* Subtle liquid-glass light sweep across the room photo */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div
          className="animate-glass-sweep absolute inset-y-0 w-1/2 opacity-60"
          style={{
            background:
              "linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.45) 45%, rgba(120,142,109,0.22) 60%, transparent 100%)",
          }}
        />
      </div>

      {/* Frosted glass card */}
      <div className="relative mx-4 w-full max-w-sm rounded-2xl border border-white/55 bg-white/55 p-6 text-foreground shadow-[0_16px_48px_rgba(39,34,31,0.16),inset_0_1px_0_rgba(255,255,255,0.85)] backdrop-blur-2xl">
        <div className="flex flex-col items-center text-center gap-4">
          {/* Layered frosted glass orb */}
          <div className="relative flex h-16 w-16 items-center justify-center">
            <span className="animate-glass-breathe absolute inset-0 rounded-full bg-accent/25 blur-md" />
            <span className="absolute inset-0 rounded-full border-2 border-white/70 border-t-accent animate-spin" style={{ animationDuration: "2.2s" }} />
            <span
              className="absolute inset-2 rounded-full border border-white/60 border-b-accent/80 animate-spin"
              style={{ animationDuration: "3.4s", animationDirection: "reverse" }}
            />
            <span className="relative flex h-9 w-9 items-center justify-center rounded-full border border-white/70 bg-white/70 text-accent shadow-inner">
              <LuSparkles size={18} />
            </span>
          </div>

          <div className="space-y-1">
            <p className="font-serif text-lg font-semibold tracking-tight text-foreground">
              {stage}
            </p>
            <div className="flex items-center justify-center gap-2 text-xs text-muted">
              {engineLabel && (
                <span className="rounded-full border border-white/70 bg-white/60 px-2.5 py-0.5 font-medium text-foreground/80">
                  {engineLabel}
                </span>
              )}
              <span className="tabular-nums font-medium">{elapsed}s</span>
            </div>
          </div>

          {/* Glass shimmer progress track */}
          <div className="h-1.5 w-full overflow-hidden rounded-full border border-white/60 bg-foreground/10">
            <div
              className="animate-glass-bar h-full w-2/5 rounded-full"
              style={{
                background:
                  "linear-gradient(90deg, rgba(120,142,109,0.2) 0%, rgba(120,142,109,0.95) 50%, rgba(255,255,255,0.9) 100%)",
              }}
            />
          </div>

          {onCancel && (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-1.5 rounded-full border border-foreground/15 bg-white/65 px-3.5 py-1.5 text-xs font-medium text-foreground/80 shadow-xs transition hover:bg-white/90 cursor-pointer"
            >
              <LuX size={13} /> Cancel
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
