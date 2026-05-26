import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { canAccessRole } from "./roles";
import { getUserTraceId, logRouteEvent } from "../app/RouteDiagnostics";

export default function ProtectedRoute({ allowedRoles, children }) {
  const { user, loading, sessionReady } = useAuth();
  const location = useLocation();

  logRouteEvent("protected route evaluated", {
    path: location.pathname,
    loading,
    sessionReady,
    allowedRoles: Array.isArray(allowedRoles) ? allowedRoles : [],
    userId: getUserTraceId(user),
    role: user?.role || "",
  });

  if (loading) {
    return <div className="loading">Checking your session...</div>;
  }

  if (!user) {
    logRouteEvent("protected route redirect", {
      reason: "missing user",
      path: location.pathname,
    });
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (allowedRoles?.length && !canAccessRole(user.role, allowedRoles)) {
    logRouteEvent("protected route redirect", {
      reason: "unauthorized role",
      path: location.pathname,
      role: user.role,
      allowedRoles,
    });
    return <Navigate to="/unauthorized" replace />;
  }

  return children;
}
