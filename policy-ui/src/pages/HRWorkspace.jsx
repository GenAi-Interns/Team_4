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
import Modal from "../ui/Modal";
import useAssistantWorkspace from "../hooks/useAssistantWorkspace";
import useRequestInbox from "../hooks/useRequestInbox";
import LoadingScreen from "../app/LoadingScreen";
import {
  buildAnalyticsSnapshot,
  buildAnalyticsSnapshotKey,
  buildWorkspaceAnalyticsKey,
} from "../services/analyticsService";

const EmployeeChat = createLazyRoute(() => import("./EmployeeChat"), "HrEmployeeChat");
const EmployeeUpload = createLazyRoute(() => import("./EmployeeUpload"), "HrEmployeeUpload");
const HRDashboard = createLazyRoute(() => import("./HRDashboard"), "HRDashboard");
const AdminRequestsPage = createLazyRoute(
  () => import("./AdminRequestsPage"),
  "HrAdminRequestsPage"
);
const ProfilePage = createLazyRoute(() => import("./ProfilePage"), "HrProfilePage");

export default function HRWorkspace() {
  const { user, token, loading: sessionLoading, sessionReady } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "hr",
    serverDocumentVisibility: "history-only",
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
  const [snapshot, setSnapshot] = useState(() =>
    buildAnalyticsSnapshot({ requests: requestInbox.requests })
  );
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [pendingChatUploadFile, setPendingChatUploadFile] = useState(null);
  const hrChatRouteActive = /\/hr\/(chat|assistant)(\/|$)/.test(location.pathname);
  const hasRestorableChat = useMemo(
    () =>
      Array.isArray(assistant.sessions) &&
      assistant.sessions.some(
        (session) => Array.isArray(session?.messages) && session.messages.length > 0
      ),
    [assistant.sessions]
  );

  useRenderDiagnostics(
    "HRWorkspace",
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
    logRouteEvent("hr workspace hydration", {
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
      const nextSnapshot = buildAnalyticsSnapshot({
        requests: requestInbox.requests,
      });
      return buildAnalyticsSnapshotKey(current) === buildAnalyticsSnapshotKey(nextSnapshot)
        ? current
        : nextSnapshot;
    });
  }, [analyticsRevision, assistantAnalyticsKey, requestInbox.requests]);

  useEffect(() => {
    if (!sessionReady || !workspaceReady || !userTraceId || !token) {
      return;
    }

    const bootKey = `docktalk-chat-boot:hr:${userTraceId}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    if (!hasRestorableChat) {
      startNewChat();
    }
    if (!hrChatRouteActive) {
      navigate("/hr/chat", { replace: true });
    }
  }, [hasRestorableChat, hrChatRouteActive, navigate, sessionReady, startNewChat, token, userTraceId, workspaceReady]);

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

  function handleUploadComplete(document) {
    assistant.handleUploadComplete(document, {
      scope: "my-document",
      message: `${document.name} uploaded as a temporary document. Embedding will continue in the background.`,
    });
    setPendingChatUploadFile(null);
    setUploadModalOpen(false);
    navigate("/hr/chat");
  }

  const sidebarSections = [
    {
      title: "Assistant",
      items: [
        { label: "Chat", to: "/hr/chat", icon: "MessageSquare" },
        {
          label: "Upload",
          icon: "Upload",
          onClick: () => setUploadModalOpen(true),
        },
      ],
    },
    {
      title: "Insights",
      items: [{ label: "Analytics", to: "/hr/analytics", icon: "BarChart3" }],
    },
    {
      title: "Requests",
      items: [{ label: "Requests", to: "/hr/requests", icon: "Briefcase" }],
    },
  ];

  const accountItems = [
    {
      label: "Voice Assistant",
      to: "/voice",
      icon: "AudioLines",
      className: "sidebarLinkVoice",
    },
    { label: "Profile", to: "/hr/profile", icon: "UserRound" },
  ];

  if (sessionLoading || !sessionReady) {
    return <LoadingScreen label="Hydrating HR session..." />;
  }

  if (!user) {
    return <LoadingScreen label="Resolving HR access..." />;
  }

  if (!assistant.hydrated) {
    return <LoadingScreen label="Hydrating HR workspace..." />;
  }

  if (!workspaceReady) {
    return <LoadingScreen label="Loading HR workspace..." />;
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk"
        workspaceName="HR"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        workspaceReady={workspaceReady}
        headerTitle="Assistant"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search analytics or chat"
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
            navigate("/hr/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/hr/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/hr/profile") },
          { label: "Chat history", onClick: () => navigate("/hr/chat") },
          { label: "Analytics", onClick: () => navigate("/hr/analytics") },
        ]}
      >
        <Suspense
          fallback={
            <SuspenseDiagnostics
              label="hr route panel"
              className="panelLoader"
              message="Loading workspace..."
            />
          }
        >
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route path="dashboard" element={<Navigate to="../chat" replace />} />
            <Route path="analytics" element={<HRDashboard snapshot={snapshot} />} />
            <Route
              path="requests"
              element={
                <AdminRequestsPage
                  requests={requestInbox.requests}
                  loading={requestInbox.loading}
                  error={requestInbox.error}
                  busyRequestIds={requestInbox.busyRequestIds}
                  onUpdateStatus={handleRequestStatusChange}
                  onReply={handleRequestReply}
                />
              }
            />
            <Route
              path="chat"
              element={
                <EmployeeChat
                  role="hr"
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
                  onOpenUpload={(file) => {
                    setPendingChatUploadFile(file || null);
                    setUploadModalOpen(true);
                  }}
                  onOpenVoice={() => navigate("/voice")}
                  canUpload
                  quickActions={[
                    {
                      label: "Leave trends",
                      prompt: "Summarize the current leave guidance and the most relevant policy sources.",
                    },
                    {
                      label: "HR policy checks",
                      prompt: "Which indexed policy documents cover reimbursement, leave, and approvals?",
                    },
                  ]}
                />
              }
            />
            <Route path="assistant" element={<Navigate to="../chat" replace />} />
            <Route path="policies" element={<Navigate to="../chat" replace />} />
            <Route path="queries" element={<Navigate to="../analytics" replace />} />
            <Route path="settings" element={<Navigate to="../chat" replace />} />
            <Route
              path="profile"
              element={
                <ProfilePage
                  user={user}
                  documents={assistant.documents}
                  requests={requestInbox.requests}
                  sessions={assistant.sessions}
                />
              }
            />
            <Route path="*" element={<Navigate to="chat" replace />} />
          </Routes>
        </Suspense>
      </WorkspaceShell>

      <Modal
        open={uploadModalOpen}
        title="Upload Temporary Document"
        subtitle="HR uploads remain temporary and use the existing upload workflow."
        onClose={() => {
          setPendingChatUploadFile(null);
          setUploadModalOpen(false);
        }}
      >
        <Suspense
          fallback={
            <SuspenseDiagnostics
              label="hr upload panel"
              className="panelLoader"
              message="Loading upload..."
            />
          }
        >
          <EmployeeUpload
            role="hr"
            title="Upload Temporary PDF"
            description="Add a temporary PDF to the HR workspace without exposing admin controls."
            initialFile={pendingChatUploadFile}
            autoUpload={Boolean(pendingChatUploadFile)}
            onUploadComplete={handleUploadComplete}
          />
        </Suspense>
      </Modal>

      <ToastViewport toasts={assistant.toasts} />
    </>
  );
}
