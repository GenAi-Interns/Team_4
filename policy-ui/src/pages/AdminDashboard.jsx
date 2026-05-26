import { Suspense, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import {
  SuspenseDiagnostics,
  createLazyRoute,
  getUserTraceId,
  logRouteEvent,
  useRenderDiagnostics,
} from "../app/RouteDiagnostics";
import WorkspaceShell from "../layout/WorkspaceShell";
import ToastViewport from "../layout/ToastViewport";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import useRequestInbox from "../hooks/useRequestInbox";
import LoadingScreen from "../app/LoadingScreen";
import ErrorBoundary from "../app/ErrorBoundary";
import {
  buildAnalyticsSnapshot,
  buildAnalyticsSnapshotKey,
  buildWorkspaceAnalyticsKey,
  normalizeAnalyticsSnapshot,
} from "../services/analyticsService";
import { logComponentEvent } from "../services/api";

const EmployeeChat = createLazyRoute(() => import("./EmployeeChat"), "AdminEmployeeChat");
const PolicyManagement = createLazyRoute(
  () => import("./PolicyManagement"),
  "AdminPolicyManagement"
);
const CompanyDocumentsPage = createLazyRoute(
  () => import("./CompanyDocumentsPage"),
  "AdminCompanyDocumentsPage"
);
const UserAnalytics = createLazyRoute(() => import("./UserAnalytics"), "AdminUserAnalytics");
const QueriesPage = createLazyRoute(() => import("./QueriesPage"), "AdminQueriesPage");
const AdminRequestsPage = createLazyRoute(
  () => import("./AdminRequestsPage"),
  "AdminRequestsPage"
);
const AdminSettingsPage = createLazyRoute(
  () => import("./AdminSettingsPage"),
  "AdminSettingsPage"
);
const ProfilePage = createLazyRoute(() => import("./ProfilePage"), "AdminProfilePage");

function buildSafeSnapshot(requests = []) {
  try {
    return normalizeAnalyticsSnapshot(buildAnalyticsSnapshot({ requests }));
  } catch (error) {
    console.error("[UI] Failed to build admin analytics snapshot", error);
    return normalizeAnalyticsSnapshot({});
  }
}

export default function AdminDashboard() {
  const { user, token, loading: sessionLoading, sessionReady } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "admin",
  });
  const { startNewChat } = assistant;
  const requestInbox = useRequestInbox({
    token,
    enabled: Boolean(sessionReady && token),
  });
  const userTraceId = getUserTraceId(user);
  const workspaceReady = assistant.workspaceReady;
  const [analyticsRevision, setAnalyticsRevision] = useState(0);
  const assistantAnalyticsKey = buildWorkspaceAnalyticsKey({
    documents: assistant.documents,
    sessions: assistant.sessions,
  });
  const [snapshot, setSnapshot] = useState(() => buildSafeSnapshot(requestInbox.requests));
  const adminChatRouteActive = /\/admin\/(chat|assistant)(\/|$)/.test(location.pathname);
  const hasRestorableChat = useMemo(
    () =>
      Array.isArray(assistant.sessions) &&
      assistant.sessions.some(
        (session) => Array.isArray(session?.messages) && session.messages.length > 0
      ),
    [assistant.sessions]
  );

  useRenderDiagnostics(
    "AdminDashboard",
    () => ({
      path: location.pathname,
      sessionReady,
      workspaceReady,
      activeSessionId: assistant.activeSession?.id || "",
      analyticsRevision,
    }),
    {
      warningThreshold: 20,
      warningWindowMs: 1500,
      logEvery: 10,
    }
  );

  useEffect(() => {
    logRouteEvent("admin dashboard mounted", {
      path: location.pathname,
      userId: userTraceId,
    });

    return () => {
      logRouteEvent("admin dashboard unmounted", {
        path: location.pathname,
      });
    };
  }, [location.pathname, userTraceId]);

  useEffect(() => {
    logRouteEvent("admin route hydration", {
      path: location.pathname,
      sessionLoading,
      sessionReady,
      userId: userTraceId,
      workspaceHydrated: assistant.hydrated,
      workspaceReady,
      activeSessionId: assistant.activeSession?.id || "",
    });
  }, [
    assistant.activeSession?.id,
    assistant.hydrated,
    location.pathname,
    sessionLoading,
    sessionReady,
    userTraceId,
    workspaceReady,
  ]);

  useEffect(() => {
    setSnapshot((current) => {
      const nextSnapshot = buildSafeSnapshot(requestInbox.requests);
      return buildAnalyticsSnapshotKey(current) === buildAnalyticsSnapshotKey(nextSnapshot)
        ? current
        : nextSnapshot;
    });
  }, [analyticsRevision, assistantAnalyticsKey, requestInbox.requests]);

  useEffect(() => {
    if (!sessionReady || !workspaceReady || !userTraceId || !token) {
      return;
    }

    const bootKey = `docktalk-chat-boot:admin:${userTraceId}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    if (!hasRestorableChat) {
      startNewChat();
    }
    if (!adminChatRouteActive) {
      navigate("/admin/chat", { replace: true });
    }
  }, [adminChatRouteActive, hasRestorableChat, navigate, sessionReady, startNewChat, token, userTraceId, workspaceReady]);

  function handlePolicyUpload(document) {
    assistant.handleUploadComplete(document, {
      scope: document.temporary ? "my-document" : "company",
      message: `${document.name} uploaded successfully as a ${document.temporary ? "temporary" : "permanent"} document. Embedding will continue in the background.`,
    });
    setAnalyticsRevision((current) => current + 1);
  }

  async function handleRequestStatusChange(requestId, status) {
    try {
      await requestInbox.setRequestStatus(requestId, status);
      assistant.pushToast(`Request moved to ${status.replace("_", " ")}.`);
      setAnalyticsRevision((current) => current + 1);
    } catch (requestError) {
      assistant.pushToast(
        requestError?.message || "Failed to update request status.",
        "error"
      );
    }
  }

  async function handleRequestReply(requestId, message) {
    try {
      await requestInbox.sendReply(requestId, message);
      assistant.pushToast("Reply sent successfully.");
      setAnalyticsRevision((current) => current + 1);
    } catch (requestError) {
      assistant.pushToast(
        requestError?.message || "Failed to send reply.",
        "error"
      );
      throw requestError;
    }
  }

  const sidebarSections = [
    {
      title: "Assistant",
      items: [{ label: "Chat", to: "/admin/chat", icon: "MessageSquare" }],
    },
    {
      title: "Management",
      items: [
        { label: "Policies", to: "/admin/policies", icon: "FileText" },
        { label: "Documents", to: "/admin/company-docs", icon: "Building2" },
        { label: "Users", to: "/admin/users", icon: "Users" },
        { label: "Requests", to: "/admin/requests", icon: "Briefcase" },
      ],
    },
  ];

  const accountItems = [
    {
      label: "Voice Assistant",
      to: "/voice",
      icon: "AudioLines",
      className: "sidebarLinkVoice",
    },
    { label: "Settings", to: "/admin/settings", icon: "Settings" },
    { label: "Profile", to: "/admin/profile", icon: "UserRound" },
  ];

  if (sessionLoading || !sessionReady) {
    return <LoadingScreen label="Hydrating admin session..." />;
  }

  if (!user) {
    return <LoadingScreen label="Resolving admin access..." />;
  }

  if (!assistant.hydrated) {
    return <LoadingScreen label="Hydrating admin workspace..." />;
  }

  if (!workspaceReady) {
    return <LoadingScreen label="Loading admin workspace..." />;
  }

  if (adminChatRouteActive && !assistant.activeSession) {
    logComponentEvent("admin chat route waiting for active session", {
      path: location.pathname,
      userId: userTraceId,
    });
    return <LoadingScreen label="Preparing admin chat..." />;
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk"
        workspaceName="Admin"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        workspaceReady={workspaceReady}
        headerTitle="Assistant"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search policies, users, requests, or chat"
        statusLabel={assistant.statusLabel}
        user={user}
        history={{
          showHistory: true,
          sessions: assistant.sessions,
          activeSessionId: assistant.activeSession?.id,
          searchTerm: assistant.historySearch,
          onSearchChange: assistant.setHistorySearch,
          onSelectSession: (sessionId) => {
            assistant.selectSession(sessionId);
            navigate("/admin/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/admin/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/admin/profile") },
          { label: "Settings", onClick: () => navigate("/admin/settings") },
        ]}
      >
        <Suspense
          fallback={
            <SuspenseDiagnostics
              label="admin route panel"
              className="panelLoader"
              message="Loading page..."
            />
          }
        >
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route path="analytics" element={<Navigate to="../chat" replace />} />
            <Route
              path="policies"
              element={
                <ErrorBoundary
                  name="Admin policies panel"
                  title="Document workspace unavailable"
                  description="The policy management panel hit an unexpected error. Retry to restore the document workspace."
                  inline
                  resetKeys={[location.pathname, assistant.documents?.length || 0]}
                  onRetry={assistant.retryWorkspaceSync}
                >
                  <PolicyManagement
                    documents={Array.isArray(assistant.documents) ? assistant.documents.filter((document) => document.origin !== "reference") : []}
                    initialUploadFile={location.state?.uploadFile || null}
                    onUploadComplete={handlePolicyUpload}
                    onDocumentAction={assistant.runDocumentAction}
                    documentActionState={assistant.documentActionState}
                    searchValue={assistant.searchValue}
                  />
                </ErrorBoundary>
              }
            />
            <Route
              path="users"
              element={
                <ErrorBoundary
                  name="Admin analytics users panel"
                  title="Analytics unavailable"
                  description="User analytics could not be rendered. Retry to rebuild the analytics panel."
                  inline
                  resetKeys={[location.pathname, snapshot.users.length, snapshot.userActivity.length]}
                  onRetry={() => setAnalyticsRevision((current) => current + 1)}
                >
                  <UserAnalytics users={snapshot.users} userActivity={snapshot.userActivity} />
                </ErrorBoundary>
              }
            />
            <Route
              path="queries"
              element={
                <ErrorBoundary
                  name="Admin analytics queries panel"
                  title="Query analytics unavailable"
                  description="The analytics data for recent queries could not be rendered. Retry to refresh the panel."
                  inline
                  resetKeys={[location.pathname, snapshot.queries.length, snapshot.topTopics.length]}
                  onRetry={() => setAnalyticsRevision((current) => current + 1)}
                >
                  <QueriesPage
                    queries={snapshot.queries}
                    topQueries={snapshot.topQueries}
                    topTopics={snapshot.topTopics}
                    queryTrend={snapshot.queryTrend}
                  />
                </ErrorBoundary>
              }
            />
            <Route
              path="requests"
              element={
                <ErrorBoundary
                  name="Admin requests panel"
                  title="Requests panel unavailable"
                  description="The request management panel failed to render. Retry to restore it."
                  inline
                  resetKeys={[location.pathname, requestInbox.requests.length]}
                  onRetry={() => setAnalyticsRevision((current) => current + 1)}
                >
                  <AdminRequestsPage
                    requests={requestInbox.requests}
                    loading={requestInbox.loading}
                    error={requestInbox.error}
                    busyRequestIds={requestInbox.busyRequestIds}
                    onUpdateStatus={handleRequestStatusChange}
                    onReply={handleRequestReply}
                  />
                </ErrorBoundary>
              }
            />
            <Route
              path="chat"
              element={
                <ErrorBoundary
                  name="Admin chat workspace"
                  title="Chat workspace unavailable"
                  description="The chat workspace hit an unexpected rendering error. Retry to recover the current session."
                  inline
                  resetKeys={[
                    location.pathname,
                    assistant.activeSession?.id || "",
                    assistant.filteredMessages?.length || 0,
                    assistant.workspaceUiState?.status || "READY",
                  ]}
                  onRetry={assistant.retryWorkspaceSync}
                >
                  <EmployeeChat
                    role="admin"
                    workspaceReady={workspaceReady}
                    session={assistant.activeSession}
                    messages={assistant.filteredMessages}
                    busy={assistant.busy}
                    workflowState={assistant.workspaceUiState}
                    onSend={assistant.sendMessage}
                    onInputFocus={assistant.notifyInputFocus}
                    onInputBlur={assistant.notifyInputBlur}
                    searchScope={assistant.searchScope}
                    onChangeScope={assistant.setSearchScope}
                    serviceMode={assistant.serviceMode}
                    onChangeServiceMode={assistant.setServiceMode}
                    activeDocument={assistant.activeDocument}
                    documents={assistant.filteredDocuments}
                    onSelectDocument={assistant.selectDocument}
                    searchValue={assistant.searchValue}
                    onRetryWorkspace={assistant.retryWorkspaceSync}
                    onOpenUpload={(file) =>
                      navigate("/admin/policies", {
                        state: file ? { uploadFile: file } : undefined,
                      })
                    }
                    onOpenVoice={() => navigate("/voice")}
                    canUpload
                    quickActions={[
                      {
                        label: "Leave coverage",
                        prompt: "Summarize the leave policy coverage across indexed company policies.",
                      },
                      {
                        label: "Travel rules",
                        prompt: "What policy documents cover travel reimbursement and approvals?",
                      },
                    ]}
                  />
                </ErrorBoundary>
              }
            />
            <Route path="assistant" element={<Navigate to="../chat" replace />} />
            <Route
              path="company-docs"
              element={
                <ErrorBoundary
                  name="Admin company documents panel"
                  title="Company documents unavailable"
                  description="The shared document panel failed to render. Retry to reload company documents."
                  inline
                  resetKeys={[location.pathname]}
                  onRetry={assistant.retryWorkspaceSync}
                >
                  <CompanyDocumentsPage
                    token={token}
                    onUploadComplete={handlePolicyUpload}
                    onDocumentAction={assistant.runDocumentAction}
                    documentActionState={assistant.documentActionState}
                  />
                </ErrorBoundary>
              }
            />
            <Route
              path="settings"
              element={
                <ErrorBoundary
                  name="Admin settings panel"
                  title="Settings panel unavailable"
                  description="The admin settings panel could not be rendered. Retry to continue."
                  inline
                  resetKeys={[location.pathname, snapshot.users.length, snapshot.documents.length]}
                  onRetry={() => setAnalyticsRevision((current) => current + 1)}
                >
                  <AdminSettingsPage snapshot={snapshot} />
                </ErrorBoundary>
              }
            />
            <Route
              path="profile"
              element={
                <ErrorBoundary
                  name="Admin profile panel"
                  title="Profile panel unavailable"
                  description="The profile panel could not be rendered. Retry to restore the profile view."
                  inline
                  resetKeys={[location.pathname, assistant.sessions?.length || 0, requestInbox.requests.length]}
                  onRetry={() => setAnalyticsRevision((current) => current + 1)}
                >
                  <ProfilePage
                    user={user}
                    documents={assistant.documents}
                    requests={requestInbox.requests}
                    sessions={assistant.sessions}
                  />
                </ErrorBoundary>
              }
            />
            <Route path="*" element={<Navigate to="chat" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
