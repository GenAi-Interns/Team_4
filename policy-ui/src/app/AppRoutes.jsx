import { Suspense, useEffect } from "react";
import { Navigate, Route, Routes, useInRouterContext } from "react-router-dom";
import ProtectedRoute from "../utils/ProtectedRoute";
import ErrorBoundary from "./ErrorBoundary";
import {
  SuspenseDiagnostics,
  createLazyRoute,
  logRouteEvent,
} from "./RouteDiagnostics";
import UnauthorizedPage from "./UnauthorizedPage";

const HomePage = createLazyRoute(() => import("../pages/HomePage"), "HomePage");
const EmployeeDashboard = createLazyRoute(
  () => import("../pages/EmployeeDashboard"),
  "EmployeeDashboard"
);
const AdminDashboard = createLazyRoute(
  () => import("../pages/AdminDashboard"),
  "AdminDashboard"
);
const HRWorkspace = createLazyRoute(() => import("../pages/HRWorkspace"), "HRWorkspace");
const Login = createLazyRoute(() => import("../pages/Login"), "Login");
const Register = createLazyRoute(() => import("../pages/Register"), "Register");
const VoiceAssistantPage = createLazyRoute(
  () => import("../pages/VoiceAssistantPage"),
  "VoiceAssistantPage"
);
const EvaluationDashboard = createLazyRoute(
  () => import("../evaluation/EvaluationDashboard"),
  "EvaluationDashboard"
);

export default function AppRoutes() {
  const inRouterContext = useInRouterContext();

  useEffect(() => {
    logRouteEvent("routes mounted", {
      inRouterContext,
      loaderMode: "declarative-routes",
      configuredLoaders: 0,
    });

    return () => {
      logRouteEvent("routes unmounted", {
        inRouterContext,
      });
    };
  }, [inRouterContext]);

  if (!inRouterContext) {
    throw new Error("AppRoutes must be rendered inside BrowserRouter.");
  }

  return (
    <Suspense
      fallback={
        <SuspenseDiagnostics
          label="application routes"
          message="Loading workspace..."
        />
      }
    >
      <Routes>
        {/* Root: redirect based on role (admin → /admin, hr → /hr, employee → /employee/chat) */}
        <Route path="/" element={<HomePage />} />
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<Register />} />
        <Route path="/unauthorized" element={<UnauthorizedPage />} />
        <Route
          path="/voice"
          element={
            <ProtectedRoute allowedRoles={["employee", "admin", "hr"]}>
              <VoiceAssistantPage />
            </ProtectedRoute>
          }
        />

        {/* Employee dashboard */}
        <Route
          path="/employee/*"
          element={
            <ProtectedRoute allowedRoles={["employee"]}>
              <EmployeeDashboard />
            </ProtectedRoute>
          }
        />

        {/* Admin dashboard — normalizeRole maps management → admin */}
        <Route
          path="/admin/*"
          element={
            <ErrorBoundary
              name="Admin routes"
              title="Admin workspace unavailable"
              description="The admin workspace hit an unexpected error while routing. Retry to reload the admin shell."
            >
              <ProtectedRoute allowedRoles={["admin"]}>
                <AdminDashboard />
              </ProtectedRoute>
            </ErrorBoundary>
          }
        />

        {/* HR workspace */}
        <Route
          path="/hr/*"
          element={
            <ProtectedRoute allowedRoles={["hr"]}>
              <HRWorkspace />
            </ProtectedRoute>
          }
        />

        {/* Legacy /management/* and /chat — redirect to role-aware root */}
        <Route
          path="/evaluation-dashboard"
          element={
            <ProtectedRoute allowedRoles={["admin", "hr"]}>
              <EvaluationDashboard />
            </ProtectedRoute>
          }
        />
        <Route path="/management/*" element={<Navigate to="/" replace />} />
        <Route path="/chat" element={<Navigate to="/" replace />} />

        {/* Catch-all */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}
