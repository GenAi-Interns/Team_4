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

const EmployeeChat = createLazyRoute(() => import("./EmployeeChat"), "EmployeeChat");
const EmployeeUpload = createLazyRoute(() => import("./EmployeeUpload"), "EmployeeUpload");
const EmployeeRequestsPage = createLazyRoute(
  () => import("./EmployeeRequestsPage"),
  "EmployeeRequestsPage"
);
const HRContactPage = createLazyRoute(() => import("./HRContactPage"), "HRContactPage");
const ProfilePage = createLazyRoute(() => import("./ProfilePage"), "EmployeeProfilePage");

export default function EmployeeDashboard() {
  const { user, token, loading: sessionLoading, sessionReady } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [pendingChatUploadFile, setPendingChatUploadFile] = useState(null);
  const uploadOnlyFilter = useMemo(() => (document) => document.origin === "upload", []);
  const assistant = useAssistantWorkspace({
    user,
    token,
    role: "employee",
    documentFilter: uploadOnlyFilter,
  });
  const requestInbox = useRequestInbox({
    token,
    enabled: Boolean(sessionReady && token),
  });
  const { startNewChat } = assistant;
  const requests = requestInbox.requests;
  const userTraceId = getUserTraceId(user);
  const workspaceReady = assistant.workspaceReady;
  const hasRestorableChat = useMemo(
    () =>
      Array.isArray(assistant.sessions) &&
      assistant.sessions.some(
        (session) => Array.isArray(session?.messages) && session.messages.length > 0
      ),
    [assistant.sessions]
  );

  useRenderDiagnostics(
    "EmployeeDashboard",
    () => ({
      path: location.pathname,
      sessionReady,
      workspaceReady,
      activeSessionId: assistant.activeSession?.id || "",
      requestCount: requests.length,
    }),
    {
      warningThreshold: 20,
      warningWindowMs: 1500,
      logEvery: 10,
    }
  );

  useEffect(() => {
    logRouteEvent("employee workspace hydration", {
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
    if (!sessionReady || !workspaceReady || !userTraceId || !token) {
      return;
    }

    const bootKey = `docktalk-chat-boot:employee:${userTraceId}`;

    if (sessionStorage.getItem(bootKey) === token) {
      return;
    }

    sessionStorage.setItem(bootKey, token);
    if (!hasRestorableChat) {
      startNewChat();
    }
    navigate("/employee/chat", { replace: true });
  }, [hasRestorableChat, navigate, sessionReady, startNewChat, token, userTraceId, workspaceReady]);

  const filteredRequests = useMemo(() => {
    if (!assistant.searchValue.trim()) {
      return requests;
    }

    const query = assistant.searchValue.toLowerCase();
    return requests.filter(
      (request) =>
        request.subject.toLowerCase().includes(query) ||
        request.description.toLowerCase().includes(query)
    );
  }, [assistant.searchValue, requests]);

  function handleUploadComplete(document) {
    assistant.handleUploadComplete(document, {
      scope: "my-document",
    });
    setPendingChatUploadFile(null);
    setUploadModalOpen(false);
    navigate("/employee/chat");
  }

  async function handleCreateRequest(payload) {
    try {
      await requestInbox.submitRequest(payload);
      assistant.pushToast("Your HR request has been submitted.");
      navigate("/employee/requests");
    } catch (requestError) {
      assistant.pushToast(
        requestError?.message || "Failed to submit request.",
        "error"
      );
      throw requestError;
    }
  }

  async function handleReplyToRequest(requestId, message) {
    try {
      await requestInbox.sendReply(requestId, message);
      assistant.pushToast("Your reply has been sent.");
    } catch (requestError) {
      assistant.pushToast(
        requestError?.message || "Unable to send your reply right now.",
        "error"
      );
      throw requestError;
    }
  }

  const sidebarSections = [
    {
      title: "Workspace",
      items: [
        { label: "Chat", to: "/employee/chat", icon: "MessageSquare" },
        {
          label: "Upload",
          icon: "Upload",
          onClick: () => setUploadModalOpen(true),
        },
        { label: "Requests", to: "/employee/requests", icon: "Briefcase" },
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
    { label: "Profile", to: "/employee/profile", icon: "UserRound" },
  ];

  if (sessionLoading || !sessionReady) {
    return <LoadingScreen label="Hydrating employee session..." />;
  }

  if (!user) {
    return <LoadingScreen label="Resolving employee access..." />;
  }

  if (!assistant.hydrated) {
    return <LoadingScreen label="Hydrating employee workspace..." />;
  }

  if (!workspaceReady) {
    return <LoadingScreen label="Loading employee workspace..." />;
  }

  return (
    <>
      <WorkspaceShell
        appName="DockTalk"
        workspaceName="Employee"
        sidebarSections={sidebarSections}
        accountItems={accountItems}
        workspaceReady={workspaceReady}
        headerTitle="Assistant"
        searchValue={assistant.searchValue}
        onSearchChange={assistant.setSearchValue}
        searchPlaceholder="Search conversations or requests"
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
            navigate("/employee/chat");
          },
          onRenameSession: assistant.renameSession,
          onDeleteSession: assistant.deleteSession,
          onNewChat: () => {
            assistant.startNewChat();
            navigate("/employee/chat");
          },
        }}
        profileMenuItems={[
          { label: "Profile", onClick: () => navigate("/employee/profile") },
          { label: "Chat history", onClick: () => navigate("/employee/chat") },
          { label: "Settings", onClick: () => navigate("/employee/profile") },
        ]}
      >
        <Suspense
          fallback={
            <SuspenseDiagnostics
              label="employee route panel"
              className="panelLoader"
              message="Loading page..."
            />
          }
        >
          <Routes>
            <Route index element={<Navigate to="chat" replace />} />
            <Route
              path="chat"
              element={
                <EmployeeChat
                  role="employee"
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
                />
              }
            />
            <Route path="upload" element={<Navigate to="../chat" replace />} />
            <Route
              path="requests"
              element={
                <EmployeeRequestsPage
                  requests={filteredRequests}
                  loading={requestInbox.loading}
                  error={requestInbox.error}
                  busyRequestIds={requestInbox.busyRequestIds}
                  onReply={handleReplyToRequest}
                />
              }
            />
            <Route
              path="hr-contact"
              element={
                <HRContactPage
                  requests={requests}
                  onSubmitRequest={handleCreateRequest}
                />
              }
            />
            <Route
              path="profile"
              element={
                <ProfilePage
                  user={user}
                  documents={assistant.documents}
                  requests={requests}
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
        title="Upload Document"
        subtitle="Add a temporary PDF and continue chatting in the same workspace."
        onClose={() => {
          setPendingChatUploadFile(null);
          setUploadModalOpen(false);
        }}
      >
        <Suspense
          fallback={
            <SuspenseDiagnostics
              label="employee upload panel"
              className="panelLoader"
              message="Loading upload..."
            />
          }
        >
          <EmployeeUpload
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
