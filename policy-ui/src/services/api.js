import axios from "axios";

export const API_BASE_URL =
  process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";

export const AUTH_STORAGE_KEY = "policygpt-auth-user";
export const TOKEN_STORAGE_KEY = "token";

const API = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function getSafeDefaultData(defaultData) {
  if (Array.isArray(defaultData) || isPlainObject(defaultData)) {
    return defaultData;
  }

  return {};
}

export function ensureArray(value, fallback = []) {
  return Array.isArray(value) ? value : fallback;
}

export function ensureObject(value, fallback = {}) {
  return isPlainObject(value) ? value : fallback;
}

export function ensureString(value, fallback = "") {
  if (typeof value === "string") {
    return value;
  }

  if (value === null || value === undefined) {
    return fallback;
  }

  return String(value);
}

export function logApiFailure(context, error, extra = {}) {
  console.error(`[API] ${context}`, {
    message: getApiErrorMessage(error, "Request failed."),
    status: error?.response?.status || error?.status || null,
    response: error?.response?.data || null,
    ...extra,
  });
}

export function logComponentEvent(context, payload = {}) {
  console.info(`[UI] ${context}`, payload);
}

export function logRenderException(context, error, errorInfo) {
  console.error(`[UI] ${context} render exception`, {
    message: error?.message || "Unknown render error",
    stack: error?.stack || "",
    componentStack: errorInfo?.componentStack || "",
  });
}

function normalizeEnvelopePayload(payload, { endpoint = "request", defaultData = {} } = {}) {
  const safeDefaultData = getSafeDefaultData(defaultData);

  if (payload === null || payload === undefined) {
    return {
      success: false,
      data: safeDefaultData,
      error: `Empty API response from ${endpoint}.`,
    };
  }

  if (
    isPlainObject(payload) &&
    ("success" in payload || "data" in payload || "error" in payload)
  ) {
    return {
      success: payload.success !== false,
      data: payload.data ?? safeDefaultData,
      error:
        payload.error === null || payload.error === undefined
          ? null
          : ensureString(payload.error, `Request failed for ${endpoint}.`),
    };
  }

  if (Array.isArray(payload) || isPlainObject(payload)) {
    return {
      success: true,
      data: payload,
      error: null,
    };
  }

  return {
    success: false,
    data: safeDefaultData,
    error: `Malformed API response from ${endpoint}.`,
  };
}

export function getApiEnvelope(response, options = {}) {
  const envelope = normalizeEnvelopePayload(response?.data, options);

  if (!envelope.success && envelope.error) {
    logApiFailure(options.endpoint || "response validation", {
      response: {
        status: response?.status || null,
        data: response?.data,
      },
      message: envelope.error,
    }, {
      phase: "validation",
    });
  }

  return envelope;
}

export function getApiData(response, options = {}) {
  const envelope = getApiEnvelope(response, options);

  if (!envelope.success) {
    const error = new Error(envelope.error || "Request failed.");
    error.response = {
      status: response?.status || null,
      data: envelope,
    };
    throw error;
  }

  return envelope.data;
}

export function getApiArray(response, { field = "", defaultData = [], endpoint = "request" } = {}) {
  const data = getApiData(response, {
    endpoint,
    defaultData: field ? { [field]: defaultData } : defaultData,
  });

  return field ? ensureArray(data?.[field], defaultData) : ensureArray(data, defaultData);
}

export function getApiObject(response, { field = "", defaultData = {}, endpoint = "request" } = {}) {
  const data = getApiData(response, {
    endpoint,
    defaultData: field ? { [field]: defaultData } : defaultData,
  });

  return field ? ensureObject(data?.[field], defaultData) : ensureObject(data, defaultData);
}

export function resolveStoredToken() {
  const directToken = localStorage.getItem(TOKEN_STORAGE_KEY);

  if (directToken) {
    return directToken;
  }

  const savedUser = localStorage.getItem(AUTH_STORAGE_KEY);

  if (!savedUser) {
    return "";
  }

  try {
    const user = JSON.parse(savedUser);
    return user?.token || "";
  } catch {
    localStorage.removeItem(AUTH_STORAGE_KEY);
    return "";
  }
}

API.interceptors.request.use((config) => {
  const token = resolveStoredToken();

  if (!token) {
    return config;
  }

  config.headers = {
    ...config.headers,
    Authorization: config.headers?.Authorization || `Bearer ${token}`,
  };

  return config;
});

API.interceptors.response.use(
  (response) => {
    const contentType = ensureString(response?.headers?.["content-type"]).toLowerCase();

    if (contentType.includes("text/html")) {
      console.error("[API] Unexpected HTML response", {
        url: response?.config?.url || "",
        status: response?.status || null,
        contentType,
      });
    }

    return response;
  },
  (error) => {
    const normalized = normalizeApiError(error);

    if (error?.response?.status === 401) {
      normalized.isAuthError = true;
      normalized.status = 401;
    }

    logApiFailure(error?.config?.url || "request failure", normalized);

    return Promise.reject(normalized);
  }
);

export function getAuthHeaders(token) {
  return token
    ? {
        Authorization: `Bearer ${token}`,
      }
    : {};
}

export function getApiErrorMessage(error, fallback = "Something went wrong.") {
  return (
    error?.response?.data?.error ||
    error?.response?.data?.message ||
    error?.response?.data?.detail ||
    error?.message ||
    fallback
  );
}

function normalizeApiError(error) {
  if (!error) {
    return new Error("Request failed.");
  }

  if (error instanceof Error) {
    error.message = getApiErrorMessage(error, error.message);
    return error;
  }

  return new Error(getApiErrorMessage(error));
}

export default API;
