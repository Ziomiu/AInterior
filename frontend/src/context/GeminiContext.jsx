import { createContext, useCallback, useContext, useEffect, useState } from "react";
import axios from "axios";
import { useSelector } from "react-redux";

const STORAGE_KEY = "ainterior_gemini_api_key";
const SOURCE_KEY = "ainterior_gemini_key_source";

const DEFAULT_MODELS = [
  {
    id: "gemini-3.1-flash-image-preview",
    label: "Gemini 3.1 Flash Image",
    subtitle: "Nano Banana 2 · Fast & recommended",
    supports_image_size: true,
    recommended: true,
    deprecated: false,
  },
  {
    id: "gemini-3-pro-image-preview",
    label: "Gemini 3 Pro Image",
    subtitle: "Nano Banana Pro · Higher reasoning & detail",
    supports_image_size: true,
    recommended: false,
    deprecated: false,
  },
  {
    id: "gemini-2.5-flash-image",
    label: "Gemini 2.5 Flash Image",
    subtitle: "Legacy · Scheduled retirement Mar 2027",
    supports_image_size: false,
    recommended: false,
    deprecated: true,
  },
];

const GeminiContext = createContext(null);

function loadStoredKey() {
  try {
    const localVal = window.localStorage.getItem(STORAGE_KEY);
    if (localVal) return { key: localVal, remember: true };
    const sessionVal = window.sessionStorage.getItem(STORAGE_KEY);
    if (sessionVal) return { key: sessionVal, remember: false };
  } catch {
    // ignore storage errors
  }
  return { key: "", remember: false };
}

function loadStoredSource() {
  try {
    const val = window.sessionStorage.getItem(SOURCE_KEY);
    if (val === "admin" || val === "byok") return val;
  } catch {
    // ignore storage errors
  }
  return "byok";
}

export function GeminiProvider({ children }) {
  const { isAuthenticated } = useSelector((state) => state.auth);
  const initial = loadStoredKey();
  const [apiKey, setApiKey] = useState(initial.key);
  const [rememberInBrowser, setRememberInBrowser] = useState(initial.remember);
  const [keySource, setKeySourceState] = useState(loadStoredSource);
  const [status, setStatus] = useState({
    models: DEFAULT_MODELS,
    aspect_ratios: ["1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],
    image_sizes: ["1K", "2K", "4K"],
    quota: {
      admin_key_configured: false,
      admin_quota_enabled: false,
      admin_daily_limit: 0,
      admin_per_user_daily_limit: 0,
      admin_remaining_today: 0,
      user_remaining_today: 0,
    },
    terms_url: "https://ai.google.dev/gemini-api/terms",
    ai_studio_url: "https://aistudio.google.com/apikey",
  });
  const [isModalOpen, setIsModalOpen] = useState(false);

  const setKeySource = useCallback((next) => {
    setKeySourceState(next);
    try {
      window.sessionStorage.setItem(SOURCE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const refreshStatus = useCallback(async () => {
    const token = window.localStorage.getItem("token");
    if (!token) return;
    try {
      const response = await axios.get("/api/gemini/status", {
        headers: { Authorization: `Bearer ${token}` },
      });
      setStatus(response.data);
      if (!apiKey && response.data?.quota?.admin_quota_enabled) {
        setKeySource("admin");
      }
    } catch {
      // Keep defaults when status endpoint is unreachable
    }
  }, [apiKey, setKeySource]);

  useEffect(() => {
    if (isAuthenticated) {
      refreshStatus();
    }
  }, [isAuthenticated, refreshStatus]);

  const saveKey = useCallback((nextKey, remember = false) => {
    const trimmed = (nextKey || "").trim();
    setApiKey(trimmed);
    setRememberInBrowser(remember);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
      window.sessionStorage.removeItem(STORAGE_KEY);
      if (trimmed) {
        if (remember) window.localStorage.setItem(STORAGE_KEY, trimmed);
        else window.sessionStorage.setItem(STORAGE_KEY, trimmed);
        setKeySource("byok");
      }
    } catch {
      // ignore storage errors
    }
  }, [setKeySource]);

  const clearKey = useCallback(() => {
    setApiKey("");
    setRememberInBrowser(false);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
      window.sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  }, []);

  const checkKey = useCallback(async (candidateKey) => {
    const token = window.localStorage.getItem("token");
    if (!token) throw new Error("You must be logged in.");
    const response = await axios.post(
      "/api/gemini/check-key",
      {},
      {
        headers: {
          Authorization: `Bearer ${token}`,
          "X-Gemini-Api-Key": (candidateKey || apiKey || "").trim(),
        },
      }
    );
    return response.data;
  }, [apiKey]);

  const canUseAdminQuota = Boolean(
    status?.quota?.admin_quota_enabled &&
    status?.quota?.admin_remaining_today > 0 &&
    status?.quota?.user_remaining_today > 0
  );
  const usingAdmin = keySource === "admin" && Boolean(status?.quota?.admin_quota_enabled);
  const geminiReady = usingAdmin ? canUseAdminQuota : Boolean(apiKey);

  const generateWithGemini = useCallback(async (payload, signal) => {
    const token = window.localStorage.getItem("token");
    if (!token) throw new Error("You must be logged in to generate images.");
    const useAdminKey = payload.use_admin_key ?? usingAdmin;
    const headers = { Authorization: `Bearer ${token}` };
    if (!useAdminKey) {
      if (!apiKey) throw new Error("Add your Gemini API key first.");
      headers["X-Gemini-Api-Key"] = apiKey;
    }
    const response = await axios.post(
      "/api/gemini/generate",
      { ...payload, use_admin_key: useAdminKey },
      { headers, signal }
    );
    if (response.data?.quota) {
      setStatus((prev) => ({ ...prev, quota: response.data.quota }));
    }
    return response.data;
  }, [apiKey, usingAdmin]);

  return (
    <GeminiContext.Provider
      value={{
        apiKey,
        rememberInBrowser,
        saveKey,
        clearKey,
        keySource,
        setKeySource,
        usingAdmin,
        canUseAdminQuota,
        geminiReady,
        status,
        refreshStatus,
        checkKey,
        generateWithGemini,
        isModalOpen,
        openModal: () => { refreshStatus(); setIsModalOpen(true); },
        closeModal: () => setIsModalOpen(false),
      }}
    >
      {children}
    </GeminiContext.Provider>
  );
}

export function useGemini() {
  const ctx = useContext(GeminiContext);
  if (!ctx) throw new Error("useGemini must be used within GeminiProvider");
  return ctx;
}
