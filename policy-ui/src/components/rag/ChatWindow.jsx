import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Bot, Sparkles } from "lucide-react";
import ChatInput from "../../chat/ChatInput";
import ChatMessage from "../../chat/ChatMessage";
import { buildMessageSourceItems } from "../../chat/sourceUtils";

const STARTER_PROMPTS = {
  personal: [
    "Summarize my uploaded document.",
    "What approvals are required in my personal file?",
    "Show the key deadlines in my uploaded policy copy.",
  ],
  company: [
    "Summarize our leave policy.",
    "What travel reimbursement rules apply?",
    "What does the remote work policy say?",
  ],
  hybrid: [
    "Compare my uploaded document with the company leave policy.",
    "What conflicts exist between my file and company guidance?",
    "Use both my uploads and company knowledge to answer this request.",
  ],
};

const BOTTOM_THRESHOLD_PX = 50;
const SCROLL_DEBOUNCE_MS = 80;

export default function ChatWindow({
  session,
  messages,
  busy,
  workflowState,
  onSend,
  searchValue,
  onSelectDocument,
  activeDocument,
  onOpenUpload,
  onOpenVoice,
  canUpload = false,
  quickActions = [],
  onInputFocus,
  onInputBlur,
  serviceMode = "company",
  role = "employee",
  documents = [],
  onRetryWorkspace,
}) {
  const chatScrollerRef = useRef(null);
  const scrollFrameRef = useRef(0);
  const scrollDebounceRef = useRef(0);
  const followGenerationRef = useRef(true);
  const scrollLockedRef = useRef(false);
  const hasMountedRef = useRef(false);
  const previousSessionIdRef = useRef("");
  const previousMessageCountRef = useRef(0);
  const previousLastMessageIdRef = useRef("");
  const previousLastMessageStatusRef = useRef("");
  const previousLastMessageContentRef = useRef("");
  const [typingDots, setTypingDots] = useState(1);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);

  const visibleMessages = useMemo(
    () =>
      Array.isArray(messages)
        ? messages
        : Array.isArray(session?.messages)
          ? session.messages
          : [],
    [messages, session?.messages]
  );
  const safeDocuments = useMemo(() => (Array.isArray(documents) ? documents : []), [documents]);
  const safeQuickActions = useMemo(
    () => (Array.isArray(quickActions) ? quickActions.filter(Boolean) : []),
    [quickActions]
  );
  const sourceItemsByMessage = useMemo(() => {
    const entries = new Map();

    visibleMessages.forEach((message) => {
      entries.set(message?.id, buildMessageSourceItems(message, safeDocuments));
    });

    return entries;
  }, [safeDocuments, visibleMessages]);
  const previousUserMessages = useMemo(() => {
    const cache = new Map();
    let latestUserMessage = null;

    visibleMessages.forEach((message, index) => {
      cache.set(index, latestUserMessage);

      if (message?.role === "user") {
        latestUserMessage = message;
      }
    });

    return cache;
  }, [visibleMessages]);
  const starterPrompts = STARTER_PROMPTS[serviceMode] || STARTER_PROMPTS.company;
  const isDegraded = workflowState?.status === "DEGRADED";
  const busyLabel = useMemo(() => {
    if (!busy) {
      return "";
    }

    if (!workflowState?.phaseLabel || workflowState.phaseLabel === "DockTalk is thinking") {
      return `DockTalk is thinking${".".repeat(typingDots)}`;
    }

    return workflowState.phaseLabel;
  }, [busy, typingDots, workflowState?.phaseLabel]);
  const lastMessage = useMemo(
    () => visibleMessages[visibleMessages.length - 1] || null,
    [visibleMessages]
  );
  const emptyStateDescription =
    role === "admin"
      ? "Ask about indexed policies, company documents, analytics, and operational decisions."
      : role === "hr"
        ? "Ask about HR policies, requests, and temporary documents without leaving the conversation."
        : "Ask about HR policies, your uploaded PDFs, or company guidance in one conversational workspace.";
  const workspaceLabel =
    serviceMode.charAt(0).toUpperCase() + serviceMode.slice(1).toLowerCase();

  const getDistanceFromBottom = useCallback((container = chatScrollerRef.current) => {
    if (!container) {
      return 0;
    }

    return container.scrollHeight - container.scrollTop - container.clientHeight;
  }, []);

  const isNearBottom = useCallback(
    (container = chatScrollerRef.current) =>
      getDistanceFromBottom(container) <= BOTTOM_THRESHOLD_PX,
    [getDistanceFromBottom]
  );

  const syncScrollLock = useCallback(
    (container = chatScrollerRef.current) => {
      const nearBottom = isNearBottom(container);
      followGenerationRef.current = nearBottom;
      scrollLockedRef.current = !nearBottom;
      setShowJumpToLatest(!nearBottom);
      return nearBottom;
    },
    [isNearBottom]
  );

  const scheduleScrollToBottom = useCallback((behavior = "auto") => {
    window.cancelAnimationFrame(scrollFrameRef.current);
    scrollFrameRef.current = window.requestAnimationFrame(() => {
      const container = chatScrollerRef.current;

      if (!container) {
        return;
      }

      container.scrollTo({
        top: container.scrollHeight,
        behavior,
      });

      window.requestAnimationFrame(() => {
        followGenerationRef.current = true;
        scrollLockedRef.current = false;
        setShowJumpToLatest(false);
      });
    });
  }, []);

  useEffect(() => {
    if (!busy) {
      setTypingDots(1);
      return undefined;
    }

    const timer = window.setInterval(() => {
      setTypingDots((current) => (current >= 3 ? 1 : current + 1));
    }, 420);

    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    const container = chatScrollerRef.current;

    if (!container) {
      return undefined;
    }

    const handleScroll = () => {
      window.clearTimeout(scrollDebounceRef.current);
      scrollDebounceRef.current = window.setTimeout(() => {
        syncScrollLock(container);
      }, SCROLL_DEBOUNCE_MS);
    };

    container.addEventListener("scroll", handleScroll, { passive: true });
    syncScrollLock(container);

    return () => {
      container.removeEventListener("scroll", handleScroll);
      window.clearTimeout(scrollDebounceRef.current);
    };
  }, [session?.id, syncScrollLock]);

  useEffect(() => {
    const container = chatScrollerRef.current;
    const currentSessionId = session?.id || "";

    if (!container) {
      return;
    }

    const sessionChanged =
      hasMountedRef.current && previousSessionIdRef.current !== currentSessionId;
    const previousMessageCount = previousMessageCountRef.current;
    const previousLastMessageId = previousLastMessageIdRef.current;
    const previousLastMessageStatus = previousLastMessageStatusRef.current;
    const previousLastMessageContent = previousLastMessageContentRef.current;
    const messageAdded = visibleMessages.length > previousMessageCount && Boolean(lastMessage);
    const generationAdvanced =
      lastMessage?.role === "assistant" &&
      lastMessage?.id === previousLastMessageId &&
      lastMessage?.status === "streaming" &&
      lastMessage?.content !== previousLastMessageContent;
    const assistantResponseCompleted =
      lastMessage?.role === "assistant" &&
      lastMessage?.id === previousLastMessageId &&
      previousLastMessageStatus &&
      previousLastMessageStatus !== "complete" &&
      lastMessage?.status === "complete";

    if (!hasMountedRef.current) {
      hasMountedRef.current = true;
      scheduleScrollToBottom("auto");
    } else if (sessionChanged) {
      scheduleScrollToBottom("auto");
    } else {
      const shouldFollowGeneration = followGenerationRef.current && !scrollLockedRef.current;

      if (messageAdded && lastMessage?.role === "user") {
        scheduleScrollToBottom("smooth");
      } else if (messageAdded && shouldFollowGeneration) {
        scheduleScrollToBottom("auto");
      } else if (generationAdvanced && shouldFollowGeneration) {
        scheduleScrollToBottom("auto");
      } else if (assistantResponseCompleted && shouldFollowGeneration) {
        scheduleScrollToBottom("smooth");
      }
    }

    previousSessionIdRef.current = currentSessionId;
    previousMessageCountRef.current = visibleMessages.length;
    previousLastMessageIdRef.current = lastMessage?.id || "";
    previousLastMessageStatusRef.current = lastMessage?.status || "";
    previousLastMessageContentRef.current = lastMessage?.content || "";
  }, [lastMessage, scheduleScrollToBottom, session?.id, visibleMessages.length]);

  useEffect(() => () => {
    window.cancelAnimationFrame(scrollFrameRef.current);
    window.clearTimeout(scrollDebounceRef.current);
  }, []);

  return (
    <div className="chatWindowV9">
      <div ref={chatScrollerRef} className="chatWindowV9Scroll">
        <div className="chatWindowV9Inner">
          {visibleMessages.length ? (
            <div className="chatWindowV9Meta">
              <div>
                <strong>{session?.title || "New chat"}</strong>
                <span>
                  {visibleMessages.length} message{visibleMessages.length === 1 ? "" : "s"}
                </span>
              </div>
            </div>
          ) : null}

          {visibleMessages.length === 0 ? (
            <div className="chatEmptyV9">
              {searchValue ? (
                <>
                  <span className="chatEyebrowV9">Conversation search</span>
                  <h2>No matching chat results</h2>
                  <p>Clear the search to restore the full conversation in this scope.</p>
                </>
              ) : (
                <>
                  <span className="chatEyebrowV9">
                    <Sparkles size={14} />
                    <span>{workspaceLabel} workspace</span>
                  </span>
                  <h2>How can I help today?</h2>
                  <p>{emptyStateDescription}</p>

                  <div className="chatPromptGridV9">
                    {starterPrompts.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => onSend?.(prompt)}
                        className="chatPromptCardV9"
                      >
                        <Bot size={16} />
                        <span>{prompt}</span>
                      </button>
                    ))}
                  </div>

                  {safeQuickActions.length ? (
                    <div className="chatPromptGridV9">
                      {safeQuickActions.map((action) => (
                        <button
                          key={action.label}
                          type="button"
                          onClick={() => onSend?.(action.prompt)}
                          className="chatPromptCardV9 chatPromptCardV9Secondary"
                        >
                          <Sparkles size={16} />
                          <span>{action.label}</span>
                        </button>
                      ))}
                    </div>
                  ) : null}
                </>
              )}
            </div>
          ) : (
            visibleMessages.map((message, index) => {
              const citations = sourceItemsByMessage.get(message?.id) || [];

              return (
                <ChatMessage
                  key={message?.id || `message-${index}`}
                  message={message}
                  citations={citations}
                  activeSourceId={activeDocument?.id || ""}
                  onSelectSource={onSelectDocument}
                  onRegenerate={
                    !busy &&
                    message?.role === "assistant" &&
                    previousUserMessages.get(index)?.content
                      ? () => onSend(previousUserMessages.get(index).content)
                      : null
                  }
                />
              );
            })
          )}

          {isDegraded ? (
            <div className="chatWorkflowCardV9 chatWorkflowCardV9Warning">
              <strong>Workspace is running in degraded mode</strong>
              <span>
                {workflowState?.phaseLabel ||
                  "Cached chat data is still available while background sync recovers."}
              </span>
              {onRetryWorkspace ? (
                <div style={{ marginTop: 12 }}>
                  <button type="button" className="primaryButton" onClick={() => onRetryWorkspace?.()}>
                    Retry sync
                  </button>
                </div>
              ) : null}
            </div>
          ) : null}

          {busy &&
          !(
            visibleMessages.length > 0 &&
            visibleMessages[visibleMessages.length - 1]?.status === "streaming" &&
            visibleMessages[visibleMessages.length - 1]?.content
          ) ? (
            <div className="chatTypingV9">
              <div className="chatTypingAvatarV9">D</div>
              <div className="chatTypingBubbleV9">
                <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <span className="typingDot" />
                  <span className="typingDot" />
                  <span className="typingDot" />
                </div>
                <span>{busyLabel}</span>
              </div>
            </div>
          ) : null}
        </div>
      </div>

      <div className="chatWindowV9Dock">
        {showJumpToLatest ? (
          <button
            type="button"
            className="assistantJumpToLatest"
            onClick={() => scheduleScrollToBottom("smooth")}
          >
            <ArrowDown size={16} />
            <span>Jump to latest</span>
          </button>
        ) : null}

        <ChatInput
          onSend={onSend}
          disableSend={busy}
          onOpenUpload={onOpenUpload}
          onOpenVoice={onOpenVoice}
          canUpload={canUpload}
          onInputFocus={onInputFocus}
          onInputBlur={onInputBlur}
          compact
        />
      </div>
    </div>
  );
}
