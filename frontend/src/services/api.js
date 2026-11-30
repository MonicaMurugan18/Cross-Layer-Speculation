// Dedicated API client for the FastAPI backend (backend/main.py).
// No component should call fetch() directly - everything goes through here.

// Base URL of the FastAPI backend. Vite inlines VITE_API_BASE_URL at BUILD
// time, so it must be set in the build environment for a deployed frontend.
//   - dev (npm run dev):   falls back to the local backend's default port
//   - production build:    falls back to "" = same-origin relative requests,
//                          so a production bundle never carries a hardcoded
//                          localhost dependency (use a reverse proxy that
//                          serves the frontend and backend on one origin, or
//                          set VITE_API_BASE_URL to the backend's public URL).
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8001" : "");
// Human-readable origin for error messages ("" means same-origin).
const API_ORIGIN_LABEL =
  API_BASE_URL || (typeof window !== "undefined" ? window.location.origin : "the server");
const REQUEST_TIMEOUT_MS = 15000;

class ApiError extends Error {
  constructor(message, { status = null, kind = "error" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.kind = kind; // "network" | "timeout" | "http" | "parse" | "error"
  }
}

async function request(path, { method = "GET", body } = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new ApiError("The request timed out. Is the backend running?", { kind: "timeout" });
    }
    throw new ApiError("Could not reach the backend. Is it running at " + API_ORIGIN_LABEL + "?", { kind: "network" });
  } finally {
    clearTimeout(timeoutId);
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    // non-JSON response body; data stays null
  }

  if (!response.ok) {
    const detail = (data && (data.detail || data.message)) || `Request failed with status ${response.status}.`;
    throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), {
      status: response.status,
      kind: "http",
    });
  }

  if (data === null) {
    throw new ApiError("The server returned an unexpected (non-JSON) response.", { kind: "parse" });
  }

  return data;
}

export function getHealth() {
  return request("/api/health");
}

export function getConfig() {
  return request("/api/config");
}

export function queryAgent(query) {
  return request("/api/agent/query", { method: "POST", body: { query } });
}

export { ApiError };
