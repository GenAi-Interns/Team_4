import { lazy, useEffect, useRef } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import { logComponentEvent } from "../services/api";

function getNowMilliseconds() {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }

  return Date.now();
}

export function getUserTraceId(user) {
  return (
    user?.id ||
    user?.employee_id ||
    user?.username ||
    user?.email ||
    ""
  );
}

export function logRouteEvent(event, payload = {}) {
  logComponentEvent(`route ${event}`, payload);
}

export function createLazyRoute(importer, label) {
  return lazy(async () => {
    const startedAt = getNowMilliseconds();
    logRouteEvent("lazy import started", { label });

    try {
      const module = await importer();

      if (!module?.default) {
        throw new Error(`Lazy route "${label}" did not provide a default export.`);
      }

      logRouteEvent("lazy import resolved", {
        label,
        durationMs: Math.round(getNowMilliseconds() - startedAt),
      });

      return module;
    } catch (error) {
      console.error(`[UI] Lazy route import failed: ${label}`, {
        label,
        message: error?.message || "Unknown dynamic import failure",
        stack: error?.stack || "",
      });
      throw error;
    }
  });
}

export function RouteTransitionDiagnostics({ scope = "app" }) {
  const location = useLocation();
  const navigationType = useNavigationType();

  useEffect(() => {
    logRouteEvent("transition", {
      scope,
      navigationType,
      path: location.pathname,
      search: location.search,
      hash: location.hash,
    });
  }, [location.hash, location.pathname, location.search, navigationType, scope]);

  return null;
}

export function useRenderDiagnostics(
  label,
  payloadFactory,
  {
    warningThreshold = 25,
    warningWindowMs = 1500,
    logEvery = 10,
  } = {}
) {
  const renderCountRef = useRef(0);
  const totalRenderCountRef = useRef(0);
  const windowStartedAtRef = useRef(getNowMilliseconds());

  const now = getNowMilliseconds();
  if (now - windowStartedAtRef.current > warningWindowMs) {
    renderCountRef.current = 0;
    windowStartedAtRef.current = now;
  }

  renderCountRef.current += 1;
  totalRenderCountRef.current += 1;
  const renderCount = renderCountRef.current;
  const totalRenders = totalRenderCountRef.current;
  const windowAgeMs = Math.round(now - windowStartedAtRef.current);
  const payload =
    typeof payloadFactory === "function" ? payloadFactory() : payloadFactory || {};

  if (renderCount <= 5 || renderCount % logEvery === 0) {
    logRouteEvent("render", {
      label,
      renderCount,
      totalRenders,
      ...payload,
    });
  }

  if (windowAgeMs <= warningWindowMs && renderCount === warningThreshold) {
    console.warn("[UI] Excessive renders detected", {
      label,
      renderCount,
      totalRenders,
      windowMs: windowAgeMs,
      ...payload,
    });
  }

  useEffect(() => {
    return () => {
      logRouteEvent("render scope disposed", {
        label,
        totalRenders: totalRenderCountRef.current,
      });
    };
  }, [label]);
}

export function SuspenseDiagnostics({
  label,
  className = "loading",
  message,
}) {
  useEffect(() => {
    logRouteEvent("suspense fallback mounted", {
      label,
      path: typeof window !== "undefined" ? window.location.pathname : "",
    });

    return () => {
      logRouteEvent("suspense fallback resolved", {
        label,
        path: typeof window !== "undefined" ? window.location.pathname : "",
      });
    };
  }, [label]);

  return <div className={className}>{message || `Loading ${label}...`}</div>;
}
