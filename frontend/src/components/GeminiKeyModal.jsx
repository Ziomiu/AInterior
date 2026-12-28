import { useEffect, useState } from "react";
import { LuCheck, LuEye, LuEyeOff, LuKeyRound, LuShieldAlert, LuTrash2, LuX } from "react-icons/lu";
import Button from "./ui/Button";
import Input from "./ui/Input";
import { useGemini } from "../context/GeminiContext";

export default function GeminiKeyModal() {
  const {
    apiKey,
    rememberInBrowser,
    saveKey,
    clearKey,
    keySource,
    setKeySource,
    status,
    checkKey,
    isModalOpen,
    closeModal,
  } = useGemini();

  const [draftKey, setDraftKey] = useState(apiKey);
  const [remember, setRemember] = useState(rememberInBrowser);
  const [showKey, setShowKey] = useState(false);
  const [checking, setChecking] = useState(false);
  const [feedback, setFeedback] = useState(null);

  useEffect(() => {
    if (isModalOpen) {
      setDraftKey(apiKey);
      setRemember(rememberInBrowser);
      setFeedback(null);
    }
  }, [isModalOpen, apiKey, rememberInBrowser]);

  if (!isModalOpen) return null;

  const quota = status?.quota || {};
  const adminEnabled = Boolean(quota.admin_quota_enabled);

  const handleSave = () => {
    const trimmed = draftKey.trim();
    if (!trimmed) {
      setFeedback({ type: "error", message: "Paste a Gemini API key or clear the saved key." });
      return;
    }
    saveKey(trimmed, remember);
    setFeedback({
      type: "success",
      message: remember
        ? "Key saved in this browser (localStorage)."
        : "Key saved for this tab session only (sessionStorage).",
    });
  };

  const handleTest = async () => {
    const trimmed = draftKey.trim();
    if (!trimmed) {
      setFeedback({ type: "error", message: "Enter a Gemini API key first." });
      return;
    }
    setChecking(true);
    setFeedback(null);
    try {
      await checkKey(trimmed);
      setFeedback({ type: "success", message: "Gemini API key accepted by Google API." });
    } catch (error) {
      setFeedback({
        type: "error",
        message: error.response?.data?.detail || error.message || "Could not verify key.",
      });
    } finally {
      setChecking(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="gemini-key-modal-title"
      onClick={closeModal}
    >
      <div
        className="w-full max-w-lg rounded-md border border-foreground/15 bg-background p-6 shadow-xl space-y-5 max-h-[90vh] overflow-y-auto"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-foreground/10 pb-3">
          <div className="flex items-center gap-2">
            <LuKeyRound className="text-accent shrink-0" size={20} />
            <h2 id="gemini-key-modal-title" className="font-serif text-xl font-bold">
              Gemini Cloud API (Optional)
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close"
            onClick={closeModal}
            className="p-1 text-muted hover:text-foreground cursor-pointer"
          >
            <LuX size={20} />
          </button>
        </div>

        <p className="text-sm text-muted">
          Self-hosted Stable Diffusion models work without any API key. Optionally connect your own
          Google Gemini API key to unlock cloud image generation and editing models.
        </p>

        {adminEnabled && (
          <fieldset className="space-y-2 border border-foreground/15 rounded-md p-3">
            <legend className="px-1 text-xs uppercase tracking-wider text-muted">Key source</legend>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setKeySource("byok")}
                className={`px-3 py-2 text-sm rounded-sm border transition-colors cursor-pointer ${
                  keySource === "byok"
                    ? "bg-foreground text-background border-foreground"
                    : "border-foreground/20 hover:bg-foreground/5"
                }`}
              >
                My API key
              </button>
              <button
                type="button"
                onClick={() => setKeySource("admin")}
                className={`px-3 py-2 text-sm rounded-sm border transition-colors cursor-pointer ${
                  keySource === "admin"
                    ? "bg-foreground text-background border-foreground"
                    : "border-foreground/20 hover:bg-foreground/5"
                }`}
              >
                Server quota ({quota.user_remaining_today}/{quota.admin_per_user_daily_limit})
              </button>
            </div>
            <p className="text-xs text-muted">
              Server daily quota remaining: {quota.admin_remaining_today}/{quota.admin_daily_limit} total ·{" "}
              {quota.user_remaining_today}/{quota.admin_per_user_daily_limit} for your account (resets 00:00 UTC).
            </p>
          </fieldset>
        )}

        {!adminEnabled && quota.admin_key_configured === false && (
          <div className="text-xs text-muted border border-foreground/10 rounded-md px-3 py-2">
            Server admin Gemini key is not configured on this instance. You can still use your own key below.
          </div>
        )}

        <div className="space-y-3">
          <label className="block text-sm font-medium" htmlFor="gemini-api-key-input">
            Your Gemini API key
          </label>
          <div className="flex gap-2">
            <Input
              id="gemini-api-key-input"
              type={showKey ? "text" : "password"}
              autoComplete="off"
              spellCheck={false}
              placeholder="AIza..."
              value={draftKey}
              onChange={(e) => setDraftKey(e.target.value)}
            />
            <button
              type="button"
              aria-label={showKey ? "Hide key" : "Show key"}
              onClick={() => setShowKey((prev) => !prev)}
              className="w-10 shrink-0 inline-flex items-center justify-center rounded-md border border-foreground/15 hover:bg-foreground/5 cursor-pointer"
            >
              {showKey ? <LuEyeOff size={16} /> : <LuEye size={16} />}
            </button>
          </div>

          <label className="flex items-center gap-2 text-xs text-muted cursor-pointer">
            <input
              type="checkbox"
              checked={remember}
              onChange={(e) => setRemember(e.target.checked)}
              className="accent-accent"
            />
            Remember in this browser (unchecked = cleared when tab closes)
          </label>

          {feedback && (
            <div
              role="status"
              className={`text-sm rounded-sm border-l-2 px-3 py-2 ${
                feedback.type === "error"
                  ? "border-red-500 bg-red-500/5"
                  : "border-accent bg-accent/10"
              }`}
            >
              {feedback.message}
            </div>
          )}

          <div className="flex flex-wrap gap-2 pt-1">
            <Button variant="accent" icon={<LuCheck size={16} />} onClick={handleSave} className="normal-case tracking-normal">
              Save key
            </Button>
            <Button
              variant="outline"
              onClick={handleTest}
              disabled={checking || !draftKey.trim()}
              className="normal-case tracking-normal"
            >
              {checking ? "Checking..." : "Test key"}
            </Button>
            {apiKey && (
              <Button
                variant="outline"
                icon={<LuTrash2 size={16} />}
                onClick={() => {
                  clearKey();
                  setDraftKey("");
                  setFeedback({ type: "success", message: "Removed key from browser storage." });
                }}
                className="normal-case tracking-normal ml-auto"
              >
                Remove
              </Button>
            )}
          </div>
        </div>

        <div className="rounded-md border border-foreground/10 bg-foreground/[0.02] p-3 text-xs text-muted space-y-1.5">
          <div className="flex items-center gap-1.5 font-medium text-foreground">
            <LuShieldAlert size={14} className="text-accent shrink-0" />
            <span>Security, privacy &amp; Terms notice</span>
          </div>
          <p>
            Your key stays in your browser and is sent over HTTPS in a request header strictly to proxy your
            request to Google&apos;s Gemini API. This server never saves or logs your key.
          </p>
          <p>
            Gemini API requires users to be 18+. Under Google&apos;s terms, unpaid/free-tier keys may be used
            to improve Google products (regional protections may apply in the EEA/UK/Switzerland); billed
            projects have paid-tier privacy protections. Restrict your key to the Gemini API in{" "}
            <a
              href={status?.ai_studio_url || "https://aistudio.google.com/apikey"}
              target="_blank"
              rel="noopener noreferrer"
              className="underline underline-offset-2 text-foreground"
            >
              Google AI Studio
            </a>{" "}
            and review the{" "}
            <a
              href={status?.terms_url || "https://ai.google.dev/gemini-api/terms"}
              target="_blank"
              rel="noopener noreferrer"
              className="underline underline-offset-2 text-foreground"
            >
              Gemini API Terms of Service
            </a>
            .
          </p>
        </div>
      </div>
    </div>
  );
}
