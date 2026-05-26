import { useEffect } from "react";
import { BrowserRouter } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { RouteTransitionDiagnostics, getUserTraceId, logRouteEvent } from "./RouteDiagnostics";
import { useAuth } from "../context/AuthContext";

function ProviderDiagnostics() {
  const { user, loading, sessionReady, role, isAuthenticated } = useAuth();
  const userTraceId = getUserTraceId(user);

  useEffect(() => {
    logRouteEvent("providers mounted", {
      router: "BrowserRouter",
      authProvider: true,
    });

    return () => {
      logRouteEvent("providers unmounted", {
        router: "BrowserRouter",
        authProvider: true,
      });
    };
  }, []);

  useEffect(() => {
    logRouteEvent("auth state changed", {
      loading,
      sessionReady,
      isAuthenticated,
      role: role || "",
      userId: userTraceId,
    });
  }, [isAuthenticated, loading, role, sessionReady, userTraceId]);

  return <RouteTransitionDiagnostics scope="app providers" />;
}

export default function AppProviders({ children }) {
  return (
    <AuthProvider>
      <BrowserRouter>
        <ProviderDiagnostics />
        {children}
      </BrowserRouter>
    </AuthProvider>
  );
}
