import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import Header from "./Header";
import WorkspaceSidebar from "./WorkspaceSidebar";
import { useAuth } from "../context/AuthContext";
import LoadingScreen from "../app/LoadingScreen";
import { useRenderDiagnostics } from "../app/RouteDiagnostics";

const SIDEBAR_KEY = "docktalk-sidebar-collapsed";

export default function WorkspaceShell({
  appName,
  workspaceName,
  sidebarSections,
  headerTitle,
  searchValue,
  onSearchChange,
  searchPlaceholder,
  statusLabel,
  user,
  children,
  secondaryAction,
  footerNote,
  history,
  accountItems,
  profileMenuItems,
  workspaceReady = true,
  loadingLabel = "Loading workspace...",
}) {
  const location = useLocation();
  const navigate = useNavigate();
  const { logout } = useAuth();
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(SIDEBAR_KEY) === "true");
  const [isCompactViewport, setIsCompactViewport] = useState(
    () => typeof window !== "undefined" && window.innerWidth < 1040
  );
  const isChatRoute = /\/(chat|assistant)(\/|$)/.test(location.pathname);
  const effectiveCollapsed = collapsed || isCompactViewport;

  useRenderDiagnostics(
    "WorkspaceShell",
    () => ({
      path: location.pathname,
      workspaceReady,
      collapsed: effectiveCollapsed,
      hasHistory: Boolean(history?.showHistory),
    }),
    {
      warningThreshold: 24,
      warningWindowMs: 1500,
      logEvery: 12,
    }
  );

  useEffect(() => {
    localStorage.setItem(SIDEBAR_KEY, String(collapsed));
  }, [collapsed]);

  useEffect(() => {
    const handleResize = () => {
      setIsCompactViewport(window.innerWidth < 1040);
    };

    handleResize();
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    const html = document.documentElement;
    const body = document.body;

    html.classList.add("workspaceHtml");
    body.classList.add("workspaceBody");

    return () => {
      html.classList.remove("workspaceHtml");
      body.classList.remove("workspaceBody");
    };
  }, []);

  if (!workspaceReady) {
    return <LoadingScreen label={loadingLabel} />;
  }

  return (
    <div
      className={`workspaceShellV9 ${effectiveCollapsed ? "workspaceShellV9Collapsed" : ""} ${
        isChatRoute ? "workspaceShellV9Chat" : ""
      }`}
    >
      <WorkspaceSidebar
        appName={appName}
        workspaceName={workspaceName}
        sections={sidebarSections}
        accountItems={accountItems}
        user={user}
        footerNote={footerNote}
        collapsed={effectiveCollapsed}
        onToggleCollapsed={() => setCollapsed((current) => !current)}
        history={history}
        onLogout={() => {
          logout();
          navigate("/login", { replace: true });
        }}
      />

      <div
        className={`workspaceMainV9 ${isChatRoute ? "workspaceMainV9Chat" : ""}`}
      >
        <Header
          appName={appName}
          workspaceName={workspaceName}
          title={headerTitle}
          statusLabel={statusLabel}
          searchValue={searchValue}
          onSearchChange={onSearchChange}
          searchPlaceholder={searchPlaceholder}
          user={user}
          secondaryAction={secondaryAction}
          profileMenuItems={profileMenuItems}
          compact={isChatRoute}
          onLogout={() => {
            logout();
            navigate("/login", { replace: true });
          }}
        />
        <main
          className={`workspaceContentV9 ${isChatRoute ? "workspaceContentV9Chat" : ""}`}
        >
          {children}
        </main>
      </div>
    </div>
  );
}
