import {
  AudioLines,
  BarChart3,
  Building2,
  Briefcase,
  ChevronLeft,
  ChevronRight,
  FileText,
  LogOut,
  MessageSquare,
  Settings,
  Upload,
  UserRound,
  Users,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import ChatHistory from "../chat/ChatHistory";

const iconMap = {
  AudioLines,
  BarChart3,
  Building2,
  Briefcase,
  FileText,
  LogOut,
  MessageSquare,
  Settings,
  Upload,
  UserRound,
  Users,
};

function SidebarItem({ item, collapsed }) {
  const Icon = iconMap[item.icon] || FileText;
  const className = `sidebarLink ${collapsed ? "sidebarLinkCollapsed" : ""} ${
    item.danger ? "sidebarLinkDanger" : ""
  } ${item.className || ""}`.trim();

  if (item.to) {
    return (
      <NavLink
        to={item.to}
        className={({ isActive }) => `${className} ${isActive ? "sidebarLinkActive" : ""}`}
        title={item.label}
      >
        <Icon size={18} />
        {!collapsed ? <span>{item.label}</span> : null}
      </NavLink>
    );
  }

  return (
    <button type="button" className={className} onClick={item.onClick} title={item.label}>
      <Icon size={18} />
      {!collapsed ? <span>{item.label}</span> : null}
    </button>
  );
}

export default function WorkspaceSidebar({
  appName,
  workspaceName,
  sections = [],
  accountItems = [],
  user,
  footerNote,
  collapsed,
  onToggleCollapsed,
  history,
  onLogout,
}) {
  const location = useLocation();
  const historyButtonRef = useRef(null);
  const historyPanelRef = useRef(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const safeSections = Array.isArray(sections) ? sections : [];
  const safeAccountItems = Array.isArray(accountItems) ? accountItems : [];
  const canStartNewChat = Boolean(history?.onNewChat);
  const isChatRoute = /\/(chat|assistant)(\/|$)/.test(location.pathname);
  const showHistory = Boolean(history?.showHistory !== false && history && isChatRoute);
  const brandInitial = String(appName || workspaceName || "D")
    .trim()
    .charAt(0)
    .toUpperCase();

  useEffect(() => {
    setHistoryOpen(false);
  }, [collapsed, location.pathname]);

  useEffect(() => {
    if (!historyOpen) {
      return undefined;
    }

    function handleOutsidePointer(event) {
      if (
        historyPanelRef.current?.contains(event.target) ||
        historyButtonRef.current?.contains(event.target)
      ) {
        return;
      }

      setHistoryOpen(false);
    }

    document.addEventListener("mousedown", handleOutsidePointer);
    return () => document.removeEventListener("mousedown", handleOutsidePointer);
  }, [historyOpen]);

  const historyPanelStyle = useMemo(
    () => {
      const viewportWidth = typeof window !== "undefined" ? window.innerWidth : 1280;
      const isSmallViewport = viewportWidth < 760;
      const isTabletViewport = viewportWidth < 980;

      return {
      position: "fixed",
      top: isSmallViewport ? 8 : 12,
      bottom: isSmallViewport ? 8 : 12,
      left: isTabletViewport ? 8 : collapsed ? 96 : 278,
      right: isSmallViewport ? 8 : "auto",
      width: isSmallViewport ? "auto" : "min(320px, calc(100vw - 32px))",
      maxWidth: "calc(100vw - 32px)",
      display: "flex",
      flexDirection: "column",
      gap: 10,
      padding: 14,
      borderRadius: 16,
      border: "1px solid rgba(148, 163, 184, 0.18)",
      background: "linear-gradient(180deg, rgba(10, 17, 31, 0.98), rgba(15, 23, 42, 0.96))",
      boxShadow: "0 18px 44px rgba(0, 0, 0, 0.34)",
      backdropFilter: "blur(18px)",
      transform: historyOpen ? "translateX(0) scale(1)" : "translateX(-6px) scale(0.985)",
      opacity: historyOpen ? 1 : 0,
      visibility: historyOpen ? "visible" : "hidden",
      pointerEvents: historyOpen ? "auto" : "none",
      transition: "opacity 0.16s ease, transform 0.16s ease, visibility 0.16s ease",
      zIndex: 1200,
      overflow: "hidden",
      };
    },
    [collapsed, historyOpen]
  );

  return (
    <aside className={`workspaceSidebarV9 ${collapsed ? "workspaceSidebarV9Collapsed" : ""}`}>
      <div className="sidebarBrand">
        <div className="workspaceHeaderBrandMark">{brandInitial}</div>
        {!collapsed ? (
          <div className="sidebarBrandCopy">
            <strong>{appName}</strong>
            <span>{workspaceName}</span>
          </div>
        ) : null}
        <button type="button" className="iconButton iconButtonSmall" onClick={onToggleCollapsed}>
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </div>

      {canStartNewChat ? (
        <div className="sidebarHistoryDock">
          <div className="sidebarHistoryControls">
            <button
              type="button"
              className={`primaryButton ${collapsed ? "sidebarNewChatCollapsed" : "fullWidth"}`}
              onClick={() => {
                setHistoryOpen(false);
                history.onNewChat?.();
              }}
              title="New chat"
            >
              {collapsed ? "+" : "New Chat"}
            </button>
          </div>

          {showHistory ? (
            <>
              <button
                ref={historyButtonRef}
                type="button"
                className={`sidebarLink ${collapsed ? "sidebarLinkCollapsed" : ""} ${
                  historyOpen ? "sidebarLinkActive" : ""
                }`}
                onClick={() => setHistoryOpen((current) => !current)}
                title="Chats"
              >
                <MessageSquare size={18} />
                {!collapsed ? <span>Chats</span> : null}
              </button>

              <div
                aria-hidden={!historyOpen}
                onClick={() => setHistoryOpen(false)}
                style={{
                  position: "fixed",
                  inset: 0,
                  zIndex: 1190,
                  background: historyOpen ? "rgba(3, 8, 16, 0.2)" : "rgba(3, 8, 16, 0)",
                  pointerEvents: historyOpen ? "auto" : "none",
                  transition: "background 0.16s ease",
                }}
              />

              <div ref={historyPanelRef} style={historyPanelStyle}>
                <div className="sidebarSectionHeader">
                  <strong>Chats</strong>
                  <button
                    type="button"
                    className="iconButton iconButtonSmall"
                    onClick={() => setHistoryOpen(false)}
                    aria-label="Close chat history"
                  >
                    <X size={14} />
                  </button>
                </div>

                <div style={{ minHeight: 0, overflow: "hidden", flex: 1, pointerEvents: "auto" }}>
                  <ChatHistory
                    sessions={Array.isArray(history?.sessions) ? history.sessions : []}
                    activeSessionId={history.activeSessionId}
                    searchTerm={history.searchTerm}
                    onSearchChange={history.onSearchChange}
                    onSelectSession={(sessionId) => {
                      history.onSelectSession?.(sessionId);
                      setHistoryOpen(false);
                    }}
                    onRenameSession={history.onRenameSession}
                    onDeleteSession={history.onDeleteSession}
                    collapsed={false}
                  />
                </div>
              </div>
            </>
          ) : null}
        </div>
      ) : null}

      <div className="sidebarSections">
        {safeSections.map((section) => (
          <div key={section.title} className="sidebarSectionGroup">
            {!collapsed ? (
              <div className="sidebarSectionHeader">
                <strong>{section.title}</strong>
              </div>
            ) : null}
            <nav className="sidebarNav">
              {(Array.isArray(section?.items) ? section.items : []).map((item) => (
                <SidebarItem
                  key={item.key || item.to || item.label}
                  item={item}
                  collapsed={collapsed}
                />
              ))}
            </nav>
          </div>
        ))}
      </div>

      <div className="sidebarFooter">
        {!collapsed ? (
          <div className="sidebarProfile">
            <div className="profileAvatar">{(user?.name || user?.username || "D").charAt(0)}</div>
            <div>
              <strong>{user?.name || user?.username}</strong>
              <span>{workspaceName}</span>
            </div>
          </div>
        ) : null}

        {safeAccountItems.length ? (
          <div className="sidebarSectionGroup">
            {!collapsed ? (
              <div className="sidebarSectionHeader">
                <strong>Account</strong>
              </div>
            ) : null}
            <nav className="sidebarNav">
              {safeAccountItems.map((item) => (
                <SidebarItem
                  key={item.key || item.to || item.label}
                  item={item}
                  collapsed={collapsed}
                />
              ))}
              <SidebarItem
                item={{
                  key: "logout",
                  label: "Logout",
                  icon: "LogOut",
                  onClick: onLogout,
                  danger: true,
                }}
                collapsed={collapsed}
              />
            </nav>
          </div>
        ) : null}

        {!collapsed && footerNote ? <small className="sidebarNote">{footerNote}</small> : null}
      </div>
    </aside>
  );
}
