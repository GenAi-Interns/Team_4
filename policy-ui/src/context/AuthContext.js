import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  clearStoredUser,
  getCurrentUser,
  STORAGE_KEY,
} from "../services/authService";
import { logComponentEvent } from "../services/api";

const AuthContext = createContext(null);
AuthContext.displayName = "AuthContext";

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const hydrationStartedAtRef = useRef(
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now()
  );

  useEffect(() => {
    logComponentEvent("auth provider mounted", {
      storageKey: STORAGE_KEY,
    });

    const saved = localStorage.getItem(STORAGE_KEY);

    if (!saved) {
      logComponentEvent("auth hydration skipped", {
        reason: "no persisted session",
      });
      setLoading(false);
      return;
    }

    let parsedUser;

    try {
      parsedUser = JSON.parse(saved);
      setUser(parsedUser);
      logComponentEvent("auth hydration restored persisted user", {
        userId:
          parsedUser?.id ||
          parsedUser?.employee_id ||
          parsedUser?.username ||
          "",
      });
    } catch {
      logComponentEvent("auth hydration failed", {
        reason: "persisted session parse failed",
      });
      clearStoredUser();
      setLoading(false);
      return;
    }

    if (!parsedUser?.token) {
      logComponentEvent("auth hydration failed", {
        reason: "persisted session missing token",
      });
      clearStoredUser();
      setLoading(false);
      return;
    }

    logComponentEvent("auth hydration request started", {
      userId:
        parsedUser?.id ||
        parsedUser?.employee_id ||
        parsedUser?.username ||
        "",
    });

    getCurrentUser()
      .then((profile) => {
        const mergedUser = {
          ...parsedUser,
          ...profile,
          token: parsedUser.token,
        };

        setUser(mergedUser);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(mergedUser));
        logComponentEvent("auth hydration request resolved", {
          userId:
            mergedUser?.id ||
            mergedUser?.employee_id ||
            mergedUser?.username ||
            "",
          role: mergedUser?.role || "",
        });
      })
      .catch((error) => {
        setUser(null);
        clearStoredUser();
        logComponentEvent("auth hydration request failed", {
          message: error?.message || "Unable to hydrate session",
        });
      })
      .finally(() => {
        const finishedAt =
          typeof performance !== "undefined" && typeof performance.now === "function"
            ? performance.now()
            : Date.now();

        logComponentEvent("auth hydration complete", {
          durationMs: Math.round(finishedAt - hydrationStartedAtRef.current),
        });
        setLoading(false);
      });
  }, []);

  const value = useMemo(
    () => ({
      user,
      loading,
      sessionReady: !loading,
      isAuthenticated: !!user,
      role: user?.role,
      token: user?.token,
      login: (authUser) => {
        setUser(authUser);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(authUser));
      },
      logout: () => {
        setUser(null);
        clearStoredUser();
      },
    }),
    [loading, user]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);

  if (!context) {
    console.error("[UI] Auth context missing", {
      message: "useAuth was called without an AuthProvider wrapper.",
    });
    throw new Error("useAuth must be used inside AuthProvider");
  }

  return context;
}
