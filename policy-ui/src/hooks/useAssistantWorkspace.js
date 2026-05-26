import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEFAULT_WORKSPACE_SCOPE,
  WORKSPACE_SCOPES,
  addUploadedDocument,
  appendMessages,
  createBackendConversationId,
  createChatMessage,
  createInitialChatState,
  createNewSessionState,
  deleteSession,
  ensureActiveSession,
  getDocumentInventory,
  getSessionTitleFromText,
  hydrateServerHistory,
  loadScopedChatState,
  normalizeSessionScope,
  promoteSessionToConversation,
  renameSession,
  saveScopedChatState,
  updateMessage,
} from "../services/chatService";
import {
  askPolicyQuestion,
  deleteChatConversation,
  getChatHistory,
  getPolicyErrorMessage,
  renameChatConversation,
} from "../services/policyService";
import {
  deleteDocumentRecord,
  getDocuments,
  reindexDocumentRecord,
  updateDocumentRecordFile,
} from "../services/documentService";
import { logApiFailure, logComponentEvent } from "../services/api";
import { useRenderDiagnostics } from "../app/RouteDiagnostics";

const HISTORY_POLL_INTERVAL_MS = 60000;
const DOCUMENT_POLL_INTERVAL_MS = 60000;
const PROGRESS_PHASES = [
  { delay: 0, phase: "thinking", label: "DockTalk is thinking" },
  { delay: 2000, phase: "searching", label: "Searching documents" },
  { delay: 5000, phase: "analyzing", label: "Analyzing policies" },
  { delay: 10000, phase: "generating", label: "Generating answer" },
];
const STREAM_STATUS_LABELS = {
  searching: "Searching documents...",
  understanding: "Understanding question...",
  generating: "Generating answer...",
  verifying: "Verifying sources...",
};

const INITIAL_ACTIVE_QUERY_STATE = {
  activeConversationId: null,
  pendingMessageId: "",
  isGenerating: false,
  phase: "idle",
  startedAt: null,
  error: null,
};

const INITIAL_WORKSPACE_UI_STATE = {
  status: "READY",
  phaseLabel: "Assistant ready",
  lastCompletedAt: null,
};

const INITIAL_HISTORY_SYNC_STATE = {
  isRefreshingHistory: false,
  isRefreshingDocuments: false,
  lastHistorySyncAt: null,
  lastDocumentSyncAt: null,
};

function buildInitialActiveQueryState() {
  return {
    ...INITIAL_ACTIVE_QUERY_STATE,
  };
}

function buildInitialWorkspaceUiState() {
  return {
    ...INITIAL_WORKSPACE_UI_STATE,
  };
}

function buildInitialHistorySyncState() {
  return {
    ...INITIAL_HISTORY_SYNC_STATE,
  };
}

function buildScopeMap(factory) {
  return Object.fromEntries(
    WORKSPACE_SCOPES.map((scope) => [scope, factory(scope)])
  );
}

function updateScopeMap(current, scope, updater, fallbackFactory) {
  const nextScope = normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE);
  const currentValue = current[nextScope] ?? fallbackFactory(nextScope);
  const nextValue =
    typeof updater === "function" ? updater(currentValue) : updater;

  if (currentValue === nextValue) {
    return current;
  }

  return {
    ...current,
    [nextScope]: nextValue,
  };
}

function getScopeValue(map, scope, fallbackFactory) {
  const normalizedScope = normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE);
  return map?.[normalizedScope] ?? fallbackFactory(normalizedScope);
}

function buildInitialMessagesState(scope = DEFAULT_WORKSPACE_SCOPE) {
  const initialState = createInitialChatState({ scope });
  return {
    sessions: initialState.sessions,
    activeSessionId: initialState.activeSessionId,
  };
}

function buildInitialDocumentState() {
  return {
    uploadedDocuments: [],
    dismissedDocumentIds: [],
  };
}

function ensureMessagesState(state, scope = DEFAULT_WORKSPACE_SCOPE) {
  const fallbackScope = normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE);
  const safeSessions = Array.isArray(state?.sessions)
    ? state.sessions.filter(Boolean)
    : [];

  if (!safeSessions.length) {
    return buildInitialMessagesState(fallbackScope);
  }

  const sessions = safeSessions.map((session) => ({
    ...session,
    scope: normalizeSessionScope(session?.scope, fallbackScope),
    messages: Array.isArray(session?.messages) ? session.messages : [],
  }));

  return {
    sessions,
    activeSessionId: sessions.some((session) => session.id === state.activeSessionId)
      ? state.activeSessionId
      : sessions[0].id,
  };
}

function toServiceState(messagesState, documentState, meta, scope = DEFAULT_WORKSPACE_SCOPE) {
  const safeState = ensureMessagesState(messagesState, scope);

  return {
    ...safeState,
    uploadedDocuments: documentState?.uploadedDocuments || [],
    dismissedDocumentIds: documentState?.dismissedDocumentIds || [],
    historyHydrated: false,
    meta: meta || {
      activeDocumentId: "",
      searchScope: normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE),
    },
  };
}

function fromServiceState(state, scope = DEFAULT_WORKSPACE_SCOPE) {
  const safeState = ensureActiveSession(state);
  const fallbackScope = normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE);

  return {
    sessions: safeState.sessions.map((session) => ({
      ...session,
      scope: normalizeSessionScope(session?.scope, fallbackScope),
    })),
    activeSessionId: safeState.activeSessionId,
  };
}

function composePersistedState(
  messagesState,
  documentState,
  historyHydrated = false,
  meta = {},
  scope = DEFAULT_WORKSPACE_SCOPE
) {
  const safeMessagesState = ensureMessagesState(messagesState, scope);

  return {
    sessions: safeMessagesState.sessions,
    activeSessionId: safeMessagesState.activeSessionId,
    uploadedDocuments: documentState?.uploadedDocuments || [],
    dismissedDocumentIds: documentState?.dismissedDocumentIds || [],
    historyHydrated,
    meta: {
      activeDocumentId: String(meta?.activeDocumentId || "").trim(),
      searchScope:
        String(meta?.searchScope || "").trim().toLowerCase() ||
        normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE),
    },
  };
}

function getActiveSession(messagesState, scope = DEFAULT_WORKSPACE_SCOPE) {
  const safeState = ensureMessagesState(messagesState, scope);
  return (
    safeState?.sessions?.find(
      (session) => session.id === safeState.activeSessionId
    ) ||
    safeState?.sessions?.[0] ||
    null
  );
}

function deriveSessionDocumentId(session) {
  const message = [...(session?.messages || [])]
    .reverse()
    .find((candidate) => candidate.documentId);

  return message?.documentId || "";
}

function isLocalSession(session) {
  return (
    (session?.source || "local") === "local" ||
    String(session?.id || "").startsWith("local-")
  );
}

function getSessionConversationId(session) {
  if (!session) {
    return null;
  }

  if (isLocalSession(session)) {
    return session.conversationId || session.conversation_id || null;
  }

  return session.conversationId || session.conversation_id || session.id || null;
}

function mergeDocumentList(documents, nextDocument) {
  if (!nextDocument?.id) {
    return documents;
  }

  return [
    nextDocument,
    ...documents.filter((document) => document.id !== nextDocument.id),
  ];
}

function removeDocumentFromList(documents, document) {
  const backendDocumentId = document?.backendDocumentId;
  const documentId = document?.documentId;

  return documents.filter((item) => {
    if (backendDocumentId !== null && backendDocumentId !== undefined) {
      return item.backendDocumentId !== backendDocumentId && item.id !== backendDocumentId;
    }

    if (documentId) {
      return item.documentId !== documentId;
    }

    return item.id !== document?.id;
  });
}

function getNormalizedBackendDocumentId(document) {
  const normalizedId = Number(document?.backendDocumentId ?? document?.id);

  if (!Number.isFinite(normalizedId) || Number.isNaN(normalizedId) || normalizedId <= 0) {
    return null;
  }

  return normalizedId;
}

function pruneUploadedDocuments(uploadedDocuments, serverItems) {
  if (!Array.isArray(uploadedDocuments) || uploadedDocuments.length === 0) {
    return uploadedDocuments;
  }

  const serverDocumentIds = new Set(
    (serverItems || [])
      .map((document) => getNormalizedBackendDocumentId(document))
      .filter((documentId) => documentId !== null)
  );

  let removedAnyDocument = false;

  const nextUploadedDocuments = uploadedDocuments.filter((document) => {
    const backendDocumentId = getNormalizedBackendDocumentId(document);

    if (backendDocumentId === null || !document?.isActionable) {
      return true;
    }

    const keepDocument = serverDocumentIds.has(backendDocumentId);

    if (!keepDocument) {
      removedAnyDocument = true;
    }

    return keepDocument;
  });

  return removedAnyDocument ? nextUploadedDocuments : uploadedDocuments;
}

function documentsAreEqual(currentDocuments, nextDocuments) {
  if (currentDocuments === nextDocuments) {
    return true;
  }

  if (!Array.isArray(currentDocuments) || !Array.isArray(nextDocuments)) {
    return false;
  }

  if (currentDocuments.length !== nextDocuments.length) {
    return false;
  }

  return currentDocuments.every((document, index) => {
    const nextDocument = nextDocuments[index];

    return (
      document?.id === nextDocument?.id &&
      document?.status === nextDocument?.status &&
      document?.documentId === nextDocument?.documentId &&
      document?.name === nextDocument?.name &&
      document?.lastReferencedAt === nextDocument?.lastReferencedAt &&
      document?.chunkCount === nextDocument?.chunkCount
    );
  });
}

function filterDocumentsForWorkspaceScope(documents, workspaceScope) {
  const normalizedScope = normalizeSessionScope(workspaceScope, DEFAULT_WORKSPACE_SCOPE);

  if (normalizedScope === "personal") {
    return documents.filter(
      (document) => document?.temporary || document?.origin === "upload"
    );
  }

  if (normalizedScope === "company") {
    return documents.filter(
      (document) => !document?.temporary && document?.origin !== "upload"
    );
  }

  return documents;
}

function buildConversationScopeMap(messagesStateByScope) {
  const scopeMap = new Map();

  WORKSPACE_SCOPES.forEach((scope) => {
    const safeState = ensureMessagesState(messagesStateByScope?.[scope], scope);
    safeState.sessions.forEach((session) => {
      const conversationId = getSessionConversationId(session);

      if (conversationId) {
        scopeMap.set(conversationId, normalizeSessionScope(session.scope, scope));
      }
    });
  });

  return scopeMap;
}

function filterHistoryItemsForScope(historyItems, targetScope, messagesStateByScope) {
  const normalizedScope = normalizeSessionScope(targetScope, DEFAULT_WORKSPACE_SCOPE);
  const scopeMap = buildConversationScopeMap(messagesStateByScope);

  return (historyItems || []).filter((item) => {
    const conversationId = item.conversation_id || `legacy:${item.id}`;
    const mappedScope = scopeMap.get(conversationId);

    if (mappedScope) {
      return mappedScope === normalizedScope;
    }

    return normalizedScope === DEFAULT_WORKSPACE_SCOPE;
  });
}

export default function useAssistantWorkspace({
  user,
  token,
  role = "employee",
  documentFilter,
  serverDocumentVisibility = "visible",
}) {
  const hydrationStartedAtRef = useRef(
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now()
  );
  const [workspaceScope, setWorkspaceScope] = useState(DEFAULT_WORKSPACE_SCOPE);
  const [chatMessagesStateByScope, setChatMessagesStateByScope] = useState(() =>
    buildScopeMap((scope) => buildInitialMessagesState(scope))
  );
  const [localDocumentStateByScope, setLocalDocumentStateByScope] = useState(() =>
    buildScopeMap(() => buildInitialDocumentState())
  );
  const [activeQueryStateByScope, setActiveQueryStateByScope] = useState(() =>
    buildScopeMap(() => buildInitialActiveQueryState())
  );
  const [workspaceUiStateByScope, setWorkspaceUiStateByScope] = useState(() =>
    buildScopeMap(() => buildInitialWorkspaceUiState())
  );
  const [historySyncStateByScope, setHistorySyncStateByScope] = useState(() =>
    buildScopeMap(() => buildInitialHistorySyncState())
  );
  const [searchValueByScope, setSearchValueByScope] = useState(() =>
    buildScopeMap(() => "")
  );
  const [historySearchByScope, setHistorySearchByScope] = useState(() =>
    buildScopeMap(() => "")
  );
  const [searchScopeByScope, setSearchScopeByScope] = useState(() =>
    buildScopeMap((scope) => scope)
  );
  const [activeDocumentIdByScope, setActiveDocumentIdByScope] = useState(() =>
    buildScopeMap(() => "")
  );
  const [hydrated, setHydrated] = useState(false);
  const [serverDocuments, setServerDocuments] = useState([]);
  const [documentActionState, setDocumentActionState] = useState({});
  const [toasts, setToasts] = useState([]);
  const activeQueryStateRef = useRef(
    buildScopeMap(() => buildInitialActiveQueryState())
  );
  const chatMessagesStateRef = useRef(
    buildScopeMap((scope) => buildInitialMessagesState(scope))
  );
  const localDocumentStateRef = useRef(buildScopeMap(() => buildInitialDocumentState()));
  const activeDocumentIdRef = useRef(buildScopeMap(() => ""));
  const searchScopeRef = useRef(buildScopeMap((scope) => scope));
  const progressTimersRef = useRef({});
  const streamedMessageIdsRef = useRef(new Set());
  const streamedAnswerBuffersRef = useRef({});
  const historyRequestVersionRef = useRef(buildScopeMap(() => 0));
  const isUserTypingRef = useRef(buildScopeMap(() => false));
  const sessionJustResetRef = useRef(buildScopeMap(() => false));
  const historyRefreshInFlightRef = useRef(buildScopeMap(() => false));
  const documentRefreshInFlightRef = useRef(false);

  useRenderDiagnostics(
    `useAssistantWorkspace:${role}`,
    () => ({
      scope: workspaceScope,
      hydrated,
      hasUser: Boolean(user),
      hasToken: Boolean(token),
    }),
    {
      warningThreshold: 30,
      warningWindowMs: 1500,
      logEvery: 20,
    }
  );

  useEffect(() => {
    logComponentEvent("assistant workspace hook mounted", {
      role,
      userId: user?.id || user?.employee_id || user?.username || "",
      hasToken: Boolean(token),
    });

    return () => {
      logComponentEvent("assistant workspace hook unmounted", {
        role,
        userId: user?.id || user?.employee_id || user?.username || "",
      });
    };
  }, [role, token, user?.employee_id, user?.id, user?.username]);

  const updateMessagesState = useCallback((scope, updater) => {
    setChatMessagesStateByScope((current) =>
      updateScopeMap(current, scope, updater, buildInitialMessagesState)
    );
  }, []);

  const updateDocumentState = useCallback((scope, updater) => {
    setLocalDocumentStateByScope((current) =>
      updateScopeMap(current, scope, updater, buildInitialDocumentState)
    );
  }, []);

  const updateActiveQueryState = useCallback((scope, updater) => {
    setActiveQueryStateByScope((current) =>
      updateScopeMap(current, scope, updater, buildInitialActiveQueryState)
    );
  }, []);

  const updateWorkspaceUiState = useCallback((scope, updater) => {
    setWorkspaceUiStateByScope((current) =>
      updateScopeMap(current, scope, updater, buildInitialWorkspaceUiState)
    );
  }, []);

  const updateHistorySyncState = useCallback((scope, updater) => {
    setHistorySyncStateByScope((current) =>
      updateScopeMap(current, scope, updater, buildInitialHistorySyncState)
    );
  }, []);

  const updateSearchValue = useCallback((scope, value) => {
    setSearchValueByScope((current) =>
      updateScopeMap(current, scope, () => value, () => "")
    );
  }, []);

  const updateHistorySearch = useCallback((scope, value) => {
    setHistorySearchByScope((current) =>
      updateScopeMap(current, scope, () => value, () => "")
    );
  }, []);

  const updateSearchScope = useCallback((scope, value) => {
    setSearchScopeByScope((current) =>
      updateScopeMap(
        current,
        scope,
        () => String(value || "").trim().toLowerCase() || scope,
        (fallbackScope) => fallbackScope
      )
    );
  }, []);

  const updateActiveDocumentId = useCallback((scope, value) => {
    setActiveDocumentIdByScope((current) =>
      updateScopeMap(current, scope, () => String(value || "").trim(), () => "")
    );
  }, []);

  const clearProgressTimers = useCallback((messageId) => {
    if (messageId) {
      (progressTimersRef.current[messageId] || []).forEach((timer) =>
        window.clearTimeout(timer)
      );
      delete progressTimersRef.current[messageId];
      return;
    }

    Object.values(progressTimersRef.current).forEach((timers) => {
      timers.forEach((timer) => window.clearTimeout(timer));
    });
    progressTimersRef.current = {};
  }, []);

  const pushToast = useCallback((message, tone = "success") => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setToasts((current) => [...current, { id, message, tone }]);
    window.setTimeout(
      () => setToasts((current) => current.filter((toast) => toast.id !== id)),
      3600
    );
  }, []);

  useEffect(() => {
    const handleSourceToast = (event) => {
      const message = String(event?.detail?.message || "").trim();
      if (!message) {
        return;
      }

      pushToast(message, event?.detail?.tone || "error");
    };

    window.addEventListener("policygpt:toast", handleSourceToast);
    return () => window.removeEventListener("policygpt:toast", handleSourceToast);
  }, [pushToast]);

  const shouldSuppressRemoteSync = useCallback((scope) => {
    const normalizedScope = normalizeSessionScope(scope, DEFAULT_WORKSPACE_SCOPE);
    const scopeQueryState = getScopeValue(
      activeQueryStateRef.current,
      normalizedScope,
      buildInitialActiveQueryState
    );

    return (
      scopeQueryState.isGenerating ||
      Boolean(isUserTypingRef.current[normalizedScope])
    );
  }, []);

  useEffect(() => {
    activeQueryStateRef.current = activeQueryStateByScope;
  }, [activeQueryStateByScope]);

  useEffect(() => {
    chatMessagesStateRef.current = chatMessagesStateByScope;
  }, [chatMessagesStateByScope]);

  useEffect(() => {
    localDocumentStateRef.current = localDocumentStateByScope;
  }, [localDocumentStateByScope]);

  useEffect(() => {
    activeDocumentIdRef.current = activeDocumentIdByScope;
  }, [activeDocumentIdByScope]);

  useEffect(() => {
    searchScopeRef.current = searchScopeByScope;
  }, [searchScopeByScope]);

  const notifyInputFocus = useCallback(() => {
    isUserTypingRef.current[workspaceScope] = true;
  }, [workspaceScope]);

  const notifyInputBlur = useCallback(() => {
    isUserTypingRef.current[workspaceScope] = false;
  }, [workspaceScope]);

  useEffect(() => {
    setHydrated(false);
    hydrationStartedAtRef.current =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now()
        : Date.now();

    if (!user) {
      logComponentEvent("workspace hydration reset", {
        role,
        reason: "missing user",
      });
      setWorkspaceScope(DEFAULT_WORKSPACE_SCOPE);
      setChatMessagesStateByScope(
        buildScopeMap((scope) => buildInitialMessagesState(scope))
      );
      setLocalDocumentStateByScope(buildScopeMap(() => buildInitialDocumentState()));
      setActiveQueryStateByScope(buildScopeMap(() => buildInitialActiveQueryState()));
      setWorkspaceUiStateByScope(buildScopeMap(() => buildInitialWorkspaceUiState()));
      setHistorySyncStateByScope(buildScopeMap(() => buildInitialHistorySyncState()));
      setSearchValueByScope(buildScopeMap(() => ""));
      setHistorySearchByScope(buildScopeMap(() => ""));
      setSearchScopeByScope(buildScopeMap((scope) => scope));
      setActiveDocumentIdByScope(buildScopeMap(() => ""));

      chatMessagesStateRef.current = buildScopeMap((scope) =>
        buildInitialMessagesState(scope)
      );
      localDocumentStateRef.current = buildScopeMap(() => buildInitialDocumentState());
      activeQueryStateRef.current = buildScopeMap(() =>
        buildInitialActiveQueryState()
      );
      activeDocumentIdRef.current = buildScopeMap(() => "");
      searchScopeRef.current = buildScopeMap((scope) => scope);
      historyRequestVersionRef.current = buildScopeMap(() => 0);
      isUserTypingRef.current = buildScopeMap(() => false);
      sessionJustResetRef.current = buildScopeMap(() => false);
      historyRefreshInFlightRef.current = buildScopeMap(() => false);
      documentRefreshInFlightRef.current = false;
      setServerDocuments([]);
      setDocumentActionState({});
      return;
    }

    logComponentEvent("workspace hydration started", {
      role,
      userId: user?.id || user?.employee_id || user?.username || "",
      hasToken: Boolean(token),
    });

    const loaded = loadScopedChatState(user);
    const nextChatMessagesByScope = buildScopeMap((scope) => {
      const loadedState = ensureActiveSession(loaded.scopes?.[scope]);
      return {
        sessions: loadedState.sessions,
        activeSessionId: loadedState.activeSessionId,
      };
    });
    const nextLocalDocumentStateByScope = buildScopeMap((scope) => ({
      uploadedDocuments: loaded.scopes?.[scope]?.uploadedDocuments || [],
      dismissedDocumentIds: loaded.scopes?.[scope]?.dismissedDocumentIds || [],
    }));
    const nextActiveQueryByScope = buildScopeMap((scope) => ({
      ...buildInitialActiveQueryState(),
      activeConversationId: getSessionConversationId(
        getActiveSession(nextChatMessagesByScope[scope], scope)
      ),
    }));
    const nextHistorySyncByScope = buildScopeMap((scope) => ({
      ...buildInitialHistorySyncState(),
      lastHistorySyncAt: loaded.scopes?.[scope]?.historyHydrated
        ? new Date().toISOString()
        : null,
    }));
    const nextSearchScopeByScope = buildScopeMap((scope) => {
      const persistedSearchScope = loaded.scopes?.[scope]?.meta?.searchScope;
      return String(persistedSearchScope || "").trim().toLowerCase() || scope;
    });
    const nextActiveDocumentIdByScope = buildScopeMap((scope) => {
      const persistedId = loaded.scopes?.[scope]?.meta?.activeDocumentId;
      return (
        String(persistedId || "").trim() ||
        deriveSessionDocumentId(getActiveSession(nextChatMessagesByScope[scope], scope)) ||
        ""
      );
    });

    chatMessagesStateRef.current = nextChatMessagesByScope;
    localDocumentStateRef.current = nextLocalDocumentStateByScope;
    activeQueryStateRef.current = nextActiveQueryByScope;
    activeDocumentIdRef.current = nextActiveDocumentIdByScope;
    searchScopeRef.current = nextSearchScopeByScope;

    WORKSPACE_SCOPES.forEach((scope) => {
      sessionJustResetRef.current[scope] = !getSessionConversationId(
        getActiveSession(nextChatMessagesByScope[scope], scope)
      );
      isUserTypingRef.current[scope] = false;
      historyRequestVersionRef.current[scope] = 0;
      historyRefreshInFlightRef.current[scope] = false;
    });
    documentRefreshInFlightRef.current = false;

    setWorkspaceScope(
      normalizeSessionScope(loaded.activeScope, DEFAULT_WORKSPACE_SCOPE)
    );
    setChatMessagesStateByScope(nextChatMessagesByScope);
    setLocalDocumentStateByScope(nextLocalDocumentStateByScope);
    setActiveQueryStateByScope(nextActiveQueryByScope);
    setWorkspaceUiStateByScope(buildScopeMap(() => buildInitialWorkspaceUiState()));
    setHistorySyncStateByScope(nextHistorySyncByScope);
    setSearchValueByScope(buildScopeMap(() => ""));
    setHistorySearchByScope(buildScopeMap(() => ""));
    setSearchScopeByScope(nextSearchScopeByScope);
    setActiveDocumentIdByScope(nextActiveDocumentIdByScope);
    logComponentEvent("workspace hydrated", {
      role,
      durationMs: Math.round(
        (
          (typeof performance !== "undefined" && typeof performance.now === "function"
            ? performance.now()
            : Date.now()) - hydrationStartedAtRef.current
        )
      ),
      workspaceScope: normalizeSessionScope(loaded.activeScope, DEFAULT_WORKSPACE_SCOPE),
      scopes: WORKSPACE_SCOPES,
    });
    setHydrated(true);
  }, [role, token, user]);

  const historyHydrationSignature = useMemo(
    () =>
      WORKSPACE_SCOPES.map(
        (scope) =>
          `${scope}:${Number(
            Boolean(
              getScopeValue(
                historySyncStateByScope,
                scope,
                buildInitialHistorySyncState
              ).lastHistorySyncAt
            )
          )}`
      ).join("|"),
    [historySyncStateByScope]
  );

  const historyHydrationStateByScope = useMemo(
    () =>
      Object.fromEntries(
        historyHydrationSignature.split("|").map((entry) => {
          const [scope, hydratedFlag] = entry.split(":");
          return [scope, hydratedFlag === "1"];
        })
      ),
    [historyHydrationSignature]
  );

  const persistedScopesState = useMemo(
    () =>
      Object.fromEntries(
        WORKSPACE_SCOPES.map((scope) => [
          scope,
          composePersistedState(
            getScopeValue(chatMessagesStateByScope, scope, buildInitialMessagesState),
            getScopeValue(localDocumentStateByScope, scope, buildInitialDocumentState),
            Boolean(historyHydrationStateByScope[scope]),
            {
              activeDocumentId: getScopeValue(activeDocumentIdByScope, scope, () => ""),
              searchScope: getScopeValue(
                searchScopeByScope,
                scope,
                (fallbackScope) => fallbackScope
              ),
            },
            scope
          ),
        ])
      ),
    [
      activeDocumentIdByScope,
      chatMessagesStateByScope,
      historyHydrationStateByScope,
      localDocumentStateByScope,
      searchScopeByScope,
    ]
  );

  useEffect(() => {
    if (!user || !hydrated) {
      return;
    }

    saveScopedChatState(user, {
      version: 2,
      activeScope: workspaceScope,
      scopes: persistedScopesState,
    });
  }, [hydrated, persistedScopesState, user, workspaceScope]);

  const refreshHistory = useCallback(
    async ({ silent = false, targetScope = workspaceScope } = {}) => {
      const normalizedScope = normalizeSessionScope(
        targetScope,
        DEFAULT_WORKSPACE_SCOPE
      );

      if (!token || !hydrated) {
        logComponentEvent("workspace history refresh skipped", {
          scope: normalizedScope,
          reason: !token ? "missing token" : "workspace not hydrated",
        });
        return;
      }

      if (shouldSuppressRemoteSync(normalizedScope)) {
        logComponentEvent("workspace history refresh suppressed", {
          scope: normalizedScope,
        });
        return;
      }

      if (historyRefreshInFlightRef.current[normalizedScope]) {
        logComponentEvent("workspace history refresh skipped", {
          scope: normalizedScope,
          reason: "refresh already in flight",
        });
        return;
      }

      historyRefreshInFlightRef.current[normalizedScope] = true;
      const requestVersion = historyRequestVersionRef.current[normalizedScope];
      const startedAt =
        typeof performance !== "undefined" && typeof performance.now === "function"
          ? performance.now()
          : Date.now();

      logComponentEvent("workspace history refresh started", {
        scope: normalizedScope,
        silent,
        requestVersion,
      });

      updateHistorySyncState(normalizedScope, (current) =>
        current.isRefreshingHistory
          ? current
          : {
              ...current,
              isRefreshingHistory: true,
            }
      );

      try {
        const items = await getChatHistory(token);

        if (
          requestVersion !== historyRequestVersionRef.current[normalizedScope] ||
          shouldSuppressRemoteSync(normalizedScope)
        ) {
          updateHistorySyncState(normalizedScope, (current) =>
            current.isRefreshingHistory
              ? {
                  ...current,
                  isRefreshingHistory: false,
                }
              : current
          );
          return;
        }

        const scopedItems = filterHistoryItemsForScope(
          items,
          normalizedScope,
          chatMessagesStateRef.current
        );

        updateMessagesState(normalizedScope, (current) => {
          const currentActiveSession = getActiveSession(current, normalizedScope);
          const protectedConversationIds = [
            currentActiveSession?.id,
            currentActiveSession?.conversationId,
          ].filter(Boolean);
          const mergedState = hydrateServerHistory(
            composePersistedState(
              current,
              getScopeValue(
                localDocumentStateRef.current,
                normalizedScope,
                buildInitialDocumentState
              ),
              true,
              {
                activeDocumentId:
                  activeDocumentIdRef.current[normalizedScope] || "",
                searchScope:
                  searchScopeRef.current[normalizedScope] || normalizedScope,
              },
              normalizedScope
            ),
            scopedItems,
            protectedConversationIds.length
              ? {
                  protectedConversationIds,
                  scope: normalizedScope,
                }
              : { scope: normalizedScope }
          );

          return fromServiceState(mergedState, normalizedScope);
        });

        updateHistorySyncState(normalizedScope, (current) => ({
          ...current,
          isRefreshingHistory: false,
          lastHistorySyncAt: new Date().toISOString(),
        }));
        logComponentEvent("workspace history refresh completed", {
          scope: normalizedScope,
          items: Array.isArray(items) ? items.length : 0,
          durationMs: Math.round(
            (
              (typeof performance !== "undefined" && typeof performance.now === "function"
                ? performance.now()
                : Date.now()) - startedAt
            )
          ),
        });
        updateWorkspaceUiState(normalizedScope, (current) =>
          current.status === "DEGRADED"
            ? {
                ...current,
                status: "READY",
                phaseLabel: "Assistant ready",
              }
            : current
        );
      } catch (error) {
        logApiFailure("workspace history refresh", error, {
          scope: normalizedScope,
        });
        updateHistorySyncState(normalizedScope, (current) =>
          current.isRefreshingHistory
            ? {
                ...current,
                isRefreshingHistory: false,
              }
            : current
        );
        updateWorkspaceUiState(normalizedScope, (current) =>
          current.status === "PROCESSING"
            ? current
            : {
                ...current,
                status: "DEGRADED",
                phaseLabel: "History sync failed. Working from cached data.",
              }
        );

        if (!silent) {
          pushToast(
            getPolicyErrorMessage(error, "Unable to load recent chat history."),
            "error"
          );
        }
      } finally {
        historyRefreshInFlightRef.current[normalizedScope] = false;
      }
    },
    [
      hydrated,
      pushToast,
      shouldSuppressRemoteSync,
      token,
      updateHistorySyncState,
      updateMessagesState,
      updateWorkspaceUiState,
      workspaceScope,
    ]
  );

  const refreshDocuments = useCallback(async () => {
    if (!token || !hydrated) {
      logComponentEvent("workspace document refresh skipped", {
        reason: !token ? "missing token" : "workspace not hydrated",
      });
      return;
    }

    if (documentRefreshInFlightRef.current) {
      logComponentEvent("workspace document refresh skipped", {
        reason: "refresh already in flight",
      });
      return;
    }

    documentRefreshInFlightRef.current = true;
    const startedAt =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now()
        : Date.now();
    logComponentEvent("workspace document refresh started", {
      scopes: WORKSPACE_SCOPES,
    });

    setHistorySyncStateByScope((current) =>
      WORKSPACE_SCOPES.reduce(
        (next, scope) =>
          updateScopeMap(
            next,
            scope,
            (scopeState) =>
              scopeState.isRefreshingDocuments
                ? scopeState
                : {
                    ...scopeState,
                    isRefreshingDocuments: true,
                  },
            buildInitialHistorySyncState
          ),
        current
      )
    );

    try {
      const items = await getDocuments(token);
      const syncTimestamp = new Date().toISOString();

      setLocalDocumentStateByScope((current) => {
        let changed = false;
        const nextState = { ...current };

        WORKSPACE_SCOPES.forEach((scope) => {
          const scopeState = getScopeValue(current, scope, buildInitialDocumentState);
          const nextUploadedDocuments = pruneUploadedDocuments(
            scopeState.uploadedDocuments,
            items
          );

          if (nextUploadedDocuments !== scopeState.uploadedDocuments) {
            changed = true;
            nextState[scope] = {
              ...scopeState,
              uploadedDocuments: nextUploadedDocuments,
            };
          }
        });

        return changed ? nextState : current;
      });
      setServerDocuments((current) => (documentsAreEqual(current, items) ? current : items));
      setHistorySyncStateByScope((current) =>
        WORKSPACE_SCOPES.reduce(
          (next, scope) =>
            updateScopeMap(
              next,
              scope,
              (scopeState) => ({
                ...scopeState,
                isRefreshingDocuments: false,
                lastDocumentSyncAt: syncTimestamp,
              }),
              buildInitialHistorySyncState
            ),
          current
        )
      );
      logComponentEvent("workspace document refresh completed", {
        items: Array.isArray(items) ? items.length : 0,
        durationMs: Math.round(
          (
            (typeof performance !== "undefined" && typeof performance.now === "function"
              ? performance.now()
              : Date.now()) - startedAt
          )
        ),
      });
      setWorkspaceUiStateByScope((current) =>
        WORKSPACE_SCOPES.reduce(
          (next, scope) =>
            updateScopeMap(
              next,
              scope,
              (scopeState) =>
                scopeState.status === "DEGRADED"
                  ? {
                      ...scopeState,
                      status: "READY",
                      phaseLabel: "Assistant ready",
                    }
                  : scopeState,
              buildInitialWorkspaceUiState
            ),
          current
        )
      );
    } catch (error) {
      logApiFailure("workspace document refresh", error, {
        scopes: WORKSPACE_SCOPES,
      });
      setHistorySyncStateByScope((current) =>
        WORKSPACE_SCOPES.reduce(
          (next, scope) =>
            updateScopeMap(
              next,
              scope,
              (scopeState) =>
                scopeState.isRefreshingDocuments
                  ? {
                      ...scopeState,
                      isRefreshingDocuments: false,
                    }
                  : scopeState,
              buildInitialHistorySyncState
            ),
          current
        )
      );
      setWorkspaceUiStateByScope((current) =>
        WORKSPACE_SCOPES.reduce(
          (next, scope) =>
            updateScopeMap(
              next,
              scope,
              (scopeState) =>
                scopeState.status === "PROCESSING"
                  ? scopeState
                  : {
                      ...scopeState,
                      status: "DEGRADED",
                      phaseLabel: "Document sync failed. Showing cached documents.",
                    },
              buildInitialWorkspaceUiState
            ),
          current
        )
      );
    } finally {
      documentRefreshInFlightRef.current = false;
    }
  }, [hydrated, token]);

  useEffect(() => {
    if (!token || !hydrated) {
      return undefined;
    }

    let disposed = false;

    const syncHistory = async (silent) => {
      if (disposed) {
        return;
      }

      await refreshHistory({ silent, targetScope: workspaceScope });
    };

    void syncHistory(false);

    const timer = window.setInterval(() => {
      void syncHistory(true);
    }, HISTORY_POLL_INTERVAL_MS);

    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [hydrated, refreshHistory, token, workspaceScope]);

  useEffect(() => {
    if (!token || !hydrated) {
      return undefined;
    }

    let disposed = false;

    const syncDocuments = async () => {
      if (disposed) {
        return;
      }

      await refreshDocuments();
    };

    void syncDocuments();

    const timer = window.setInterval(() => {
      void syncDocuments();
    }, DOCUMENT_POLL_INTERVAL_MS);

    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [hydrated, refreshDocuments, token]);

  useEffect(
    () => () => {
      clearProgressTimers();
    },
    [clearProgressTimers]
  );

  const scopeSessionCounts = useMemo(
    () =>
      Object.fromEntries(
        WORKSPACE_SCOPES.map((scope) => [
          scope,
          ensureMessagesState(chatMessagesStateByScope[scope], scope).sessions.length,
        ])
      ),
    [chatMessagesStateByScope]
  );

  const chatMessagesState = useMemo(
    () => ensureMessagesState(chatMessagesStateByScope[workspaceScope], workspaceScope),
    [chatMessagesStateByScope, workspaceScope]
  );
  const activeQueryState = useMemo(
    () =>
      getScopeValue(
        activeQueryStateByScope,
        workspaceScope,
        buildInitialActiveQueryState
      ),
    [activeQueryStateByScope, workspaceScope]
  );
  const workspaceUiState = useMemo(
    () =>
      getScopeValue(
        workspaceUiStateByScope,
        workspaceScope,
        buildInitialWorkspaceUiState
      ),
    [workspaceUiStateByScope, workspaceScope]
  );
  const historySyncState = useMemo(
    () =>
      getScopeValue(
        historySyncStateByScope,
        workspaceScope,
        buildInitialHistorySyncState
      ),
    [historySyncStateByScope, workspaceScope]
  );
  const searchValue = getScopeValue(searchValueByScope, workspaceScope, () => "");
  const historySearch = getScopeValue(historySearchByScope, workspaceScope, () => "");
  const searchScope = getScopeValue(
    searchScopeByScope,
    workspaceScope,
    (scope) => scope
  );
  const activeDocumentId = getScopeValue(
    activeDocumentIdByScope,
    workspaceScope,
    () => ""
  );

  const sessions = useMemo(() => chatMessagesState.sessions, [chatMessagesState.sessions]);
  const activeSession = useMemo(
    () => getActiveSession(chatMessagesState, workspaceScope),
    [chatMessagesState, workspaceScope]
  );
  const busy = activeQueryState.isGenerating;
  const workspaceReady = Boolean(user) && hydrated;

  useEffect(() => {
    logComponentEvent("workspace readiness changed", {
      role,
      hydrated,
      workspaceReady,
      userId: user?.id || user?.employee_id || user?.username || "",
      scope: workspaceScope,
    });
  }, [hydrated, role, user?.employee_id, user?.id, user?.username, workspaceReady, workspaceScope]);

  const allLocalDocuments = useMemo(() => {
    const merged = new Map();

    WORKSPACE_SCOPES.forEach((scope) => {
      const persistedState = persistedScopesState[scope];

      getDocumentInventory(persistedState).forEach((document) => {
        if (!document?.id) {
          return;
        }

        merged.set(document.id, {
          ...merged.get(document.id),
          ...document,
        });
      });
    });

    return Array.from(merged.values());
  }, [persistedScopesState]);

  const visibleServerDocuments = useMemo(() => {
    if (serverDocumentVisibility === "history-only") {
      return [];
    }

    return serverDocuments;
  }, [serverDocumentVisibility, serverDocuments]);

  const documents = useMemo(() => {
    const merged = new Map();

    [...allLocalDocuments, ...visibleServerDocuments]
      .filter((document) => (documentFilter ? documentFilter(document) : true))
      .forEach((document) => {
        if (!document?.id) {
          return;
        }

        merged.set(document.id, {
          ...merged.get(document.id),
          ...document,
        });
      });

    return Array.from(merged.values());
  }, [allLocalDocuments, documentFilter, visibleServerDocuments]);

  const scopeDocuments = useMemo(
    () => filterDocumentsForWorkspaceScope(documents, workspaceScope),
    [documents, workspaceScope]
  );

  const activeDocument = useMemo(
    () =>
      scopeDocuments.find((document) => document.documentId === activeDocumentId) || null,
    [activeDocumentId, scopeDocuments]
  );

  const filteredDocuments = useMemo(() => {
    if (!searchValue.trim()) {
      return scopeDocuments;
    }

    const query = searchValue.toLowerCase();
    return scopeDocuments.filter((document) => {
      const content =
        `${document.name || ""} ${document.scopeLabel || ""} ${document.status || ""}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [scopeDocuments, searchValue]);

  const filteredMessages = useMemo(() => {
    const messages = activeSession?.messages || [];

    if (!searchValue.trim()) {
      return messages;
    }

    const query = searchValue.toLowerCase();
    return messages.filter((message) => {
      const content =
        `${message.content || ""} ${(message.sources || []).join(" ")} ${message.documentName || ""} ${message.documentId || ""}`
          .toLowerCase();
      return content.includes(query);
    });
  }, [activeSession, searchValue]);

  const statusLabel = useMemo(() => {
    if (workspaceUiState.status === "PROCESSING") {
      return workspaceUiState.phaseLabel || "Processing";
    }

    if (workspaceUiState.status === "DEGRADED") {
      return workspaceUiState.phaseLabel || "Working in degraded mode";
    }

    if (workspaceUiState.status === "COMPLETE") {
      return "Answer ready";
    }

    if (workspaceUiState.status === "ERROR") {
      return workspaceUiState.phaseLabel || "Request failed";
    }

    return "Assistant ready";
  }, [workspaceUiState]);

  useEffect(() => {
    if (!activeSession) {
      return;
    }

    const preferredDocumentId = deriveSessionDocumentId(activeSession);

    if (preferredDocumentId) {
      if (activeDocumentId !== preferredDocumentId) {
        updateActiveDocumentId(workspaceScope, preferredDocumentId);
      }
      return;
    }

    if (
      activeDocumentId &&
      scopeDocuments.some((document) => document.documentId === activeDocumentId)
    ) {
      return;
    }

    const nextDocumentId = scopeDocuments[0]?.documentId || "";

    if (activeDocumentId !== nextDocumentId) {
      updateActiveDocumentId(workspaceScope, nextDocumentId);
    }
  }, [
    activeDocumentId,
    activeSession,
    scopeDocuments,
    updateActiveDocumentId,
    workspaceScope,
  ]);

  const scheduleProgressUpdates = useCallback(
    (scope, messageId) => {
      clearProgressTimers(messageId);

      const timers = PROGRESS_PHASES.map(({ delay, phase, label }) =>
        window.setTimeout(() => {
          updateActiveQueryState(scope, (current) => {
            if (!current.isGenerating || current.pendingMessageId !== messageId) {
              return current;
            }

            return {
              ...current,
              phase,
            };
          });

          updateWorkspaceUiState(scope, (current) => {
            if (current.status !== "PROCESSING") {
              return current;
            }

            return {
              ...current,
              status: "PROCESSING",
              phaseLabel: label,
            };
          });
        }, delay)
      );

      progressTimersRef.current[messageId] = timers;
    },
    [clearProgressTimers, updateActiveQueryState, updateWorkspaceUiState]
  );

  async function sendMessage(question) {
    const value = question.trim();
    const targetScope = workspaceScope;

    if (!value || activeQueryStateRef.current[targetScope]?.isGenerating || !token) {
      return;
    }

    const currentMessagesState = getScopeValue(
      chatMessagesStateRef.current,
      targetScope,
      buildInitialMessagesState
    );
    const currentDocumentState = getScopeValue(
      localDocumentStateRef.current,
      targetScope,
      buildInitialDocumentState
    );
    const scopeSearchScope = searchScopeRef.current[targetScope] || targetScope;
    const scopeActiveDocumentId = activeDocumentIdRef.current[targetScope] || "";
    const session = getActiveSession(currentMessagesState, targetScope);
    const sessionId = session.id;
    const requestConversationId =
      session.conversationId || createBackendConversationId();
    const payload = {
      question: value,
      scope: scopeSearchScope,
      mode: targetScope,
      documentId: scopeActiveDocumentId,
      conversationId: requestConversationId,
      conversationTitle:
        session.title && session.title !== "New chat"
          ? session.title
          : getSessionTitleFromText(value),
      userId: user?.id || user?.employee_id || user?.username || "",
    };
    const userMessage = createChatMessage({
      role: "user",
      content: value,
      scope: targetScope,
      documentId: payload.documentId,
    });
    const assistantMessage = {
      ...createChatMessage({
        role: "assistant",
        content: "",
        status: "streaming",
        scope: targetScope,
        documentId: payload.documentId,
      }),
      placeholderActive: true,
    };

    streamedMessageIdsRef.current.delete(assistantMessage.id);
    streamedAnswerBuffersRef.current[assistantMessage.id] = "";
    sessionJustResetRef.current[targetScope] = false;

    updateMessagesState(targetScope, (current) =>
      fromServiceState(
        appendMessages(
          toServiceState(
            current,
            currentDocumentState,
            {
              activeDocumentId: scopeActiveDocumentId,
              searchScope: scopeSearchScope,
            },
            targetScope
          ),
          sessionId,
          [userMessage, assistantMessage]
        ),
        targetScope
      )
    );
    updateActiveQueryState(targetScope, {
      activeConversationId: requestConversationId,
      pendingMessageId: assistantMessage.id,
      isGenerating: true,
      phase: "thinking",
      startedAt: new Date().toISOString(),
      error: null,
    });
    updateWorkspaceUiState(targetScope, (current) => ({
      ...current,
      status: "PROCESSING",
      phaseLabel: PROGRESS_PHASES[0].label,
    }));

    scheduleProgressUpdates(targetScope, assistantMessage.id);

    try {
      const fullAnswer = await askPolicyQuestion(
        payload,
        token,
        (partialAnswer) => {
          streamedMessageIdsRef.current.add(assistantMessage.id);
          streamedAnswerBuffersRef.current[assistantMessage.id] = partialAnswer || "";

          updateMessagesState(targetScope, (current) =>
            fromServiceState(
              updateMessage(
                toServiceState(
                  current,
                  currentDocumentState,
                  {
                    activeDocumentId: scopeActiveDocumentId,
                    searchScope: scopeSearchScope,
                  },
                  targetScope
                ),
                sessionId,
                assistantMessage.id,
                () => ({
                  content: partialAnswer,
                  placeholderActive: false,
                  status: "streaming",
                })
              ),
              targetScope
            )
          );
        },
        (metadata) => {
          updateMessagesState(targetScope, (current) => {
            const serviceState = toServiceState(
              current,
              currentDocumentState,
              {
                activeDocumentId: scopeActiveDocumentId,
                searchScope: scopeSearchScope,
              },
              targetScope
            );
            const targetSessionId = serviceState.sessions.some(
              (sessionItem) => sessionItem.id === requestConversationId
            )
              ? requestConversationId
              : sessionId;

            return fromServiceState(
              updateMessage(
                serviceState,
                targetSessionId,
                assistantMessage.id,
                (message) => ({
                  ...message,
                  ...metadata,
                  status: message.status,
                })
              ),
              targetScope
            );
          });
        },
        (event) => {
          if (event?.type !== "status" || !STREAM_STATUS_LABELS[event.status]) {
            return;
          }

          const nextLabel = STREAM_STATUS_LABELS[event.status];

          updateActiveQueryState(targetScope, (current) =>
            current.isGenerating
              ? {
                  ...current,
                  phase: event.status,
                }
              : current
          );
          updateWorkspaceUiState(targetScope, (current) => ({
            ...current,
            status: current.status === "ERROR" ? "ERROR" : "PROCESSING",
            phaseLabel: nextLabel,
          }));
        }
      );

      clearProgressTimers(assistantMessage.id);

      const shouldPromoteSession = isLocalSession(session);
      const resolvedSessionId =
        shouldPromoteSession && sessionId !== requestConversationId
          ? requestConversationId
          : sessionId;

      if (shouldPromoteSession) {
        updateMessagesState(targetScope, (current) =>
          fromServiceState(
            promoteSessionToConversation(
              toServiceState(
                current,
                currentDocumentState,
                {
                  activeDocumentId: scopeActiveDocumentId,
                  searchScope: scopeSearchScope,
                },
                targetScope
              ),
              sessionId,
              requestConversationId
            ),
            targetScope
          )
        );
      }

      const finalRenderedAnswer =
        streamedAnswerBuffersRef.current[assistantMessage.id] || fullAnswer || "";

      if (!streamedMessageIdsRef.current.has(assistantMessage.id)) {
        updateMessagesState(targetScope, (current) =>
          fromServiceState(
            updateMessage(
              toServiceState(
                current,
                currentDocumentState,
                {
                  activeDocumentId: scopeActiveDocumentId,
                  searchScope: scopeSearchScope,
                },
                targetScope
              ),
              resolvedSessionId,
              assistantMessage.id,
              () => ({
                content: finalRenderedAnswer,
                placeholderActive: false,
                status: "complete",
              })
            ),
            targetScope
          )
        );
      } else {
        updateMessagesState(targetScope, (current) =>
          fromServiceState(
            updateMessage(
              toServiceState(
                current,
                currentDocumentState,
                {
                  activeDocumentId: scopeActiveDocumentId,
                  searchScope: scopeSearchScope,
                },
                targetScope
              ),
              resolvedSessionId,
              assistantMessage.id,
              (message) => ({
                ...message,
                placeholderActive: false,
                status: "complete",
              })
            ),
            targetScope
          )
        );
      }

      updateActiveQueryState(targetScope, {
        activeConversationId: requestConversationId,
        pendingMessageId: "",
        isGenerating: false,
        phase: "complete",
        startedAt: null,
        error: null,
      });
      updateWorkspaceUiState(targetScope, (current) => ({
        ...current,
        status: "COMPLETE",
        phaseLabel: "Answer ready",
        lastCompletedAt: new Date().toISOString(),
      }));
    } catch (error) {
      clearProgressTimers(assistantMessage.id);

      const message = getPolicyErrorMessage(error, "Unable to reach DockTalk right now.");

      updateMessagesState(targetScope, (current) =>
        fromServiceState(
          updateMessage(
            toServiceState(
              current,
              currentDocumentState,
              {
                activeDocumentId: scopeActiveDocumentId,
                searchScope: scopeSearchScope,
              },
              targetScope
            ),
            sessionId,
            assistantMessage.id,
            () => ({
              content: message,
              placeholderActive: false,
              status: "error",
            })
          ),
          targetScope
        )
      );
      updateActiveQueryState(targetScope, {
        activeConversationId: getSessionConversationId(session),
        pendingMessageId: "",
        isGenerating: false,
        phase: "error",
        startedAt: null,
        error: message,
      });
      updateWorkspaceUiState(targetScope, (current) => ({
        ...current,
        status: "ERROR",
        phaseLabel: "Request failed",
      }));
      pushToast(message, "error");
    } finally {
      delete streamedAnswerBuffersRef.current[assistantMessage.id];
    }
  }

  const startNewChat = useCallback(() => {
    const targetScope = workspaceScope;
    const currentMessagesState = getScopeValue(
      chatMessagesStateRef.current,
      targetScope,
      buildInitialMessagesState
    );
    const currentDocumentState = getScopeValue(
      localDocumentStateRef.current,
      targetScope,
      buildInitialDocumentState
    );
    const pendingMessageId =
      activeQueryStateRef.current[targetScope]?.pendingMessageId || "";

    historyRequestVersionRef.current[targetScope] += 1;
    clearProgressTimers(pendingMessageId);
    streamedMessageIdsRef.current.clear();
    isUserTypingRef.current[targetScope] = false;
    sessionJustResetRef.current[targetScope] = true;

    const nextState = createNewSessionState(
      toServiceState(
        currentMessagesState,
        currentDocumentState,
        {
          activeDocumentId: activeDocumentIdRef.current[targetScope] || "",
          searchScope: searchScopeRef.current[targetScope] || targetScope,
        },
        targetScope
      )
    );
    const nextMessagesState = fromServiceState(nextState, targetScope);
    const nextActiveQueryState = {
      ...buildInitialActiveQueryState(),
      activeConversationId: null,
    };

    chatMessagesStateRef.current = {
      ...chatMessagesStateRef.current,
      [targetScope]: nextMessagesState,
    };
    activeQueryStateRef.current = {
      ...activeQueryStateRef.current,
      [targetScope]: nextActiveQueryState,
    };
    updateMessagesState(targetScope, nextMessagesState);
    updateActiveDocumentId(targetScope, "");
    updateSearchScope(targetScope, targetScope);
    updateActiveQueryState(targetScope, nextActiveQueryState);
    updateWorkspaceUiState(targetScope, (current) => ({
      ...current,
      status: "READY",
      phaseLabel: "Assistant ready",
    }));
    updateHistorySyncState(targetScope, (current) => ({
      ...current,
      isRefreshingHistory: false,
      isRefreshingDocuments: false,
    }));
  }, [
    clearProgressTimers,
    updateActiveDocumentId,
    updateActiveQueryState,
    updateHistorySyncState,
    updateMessagesState,
    updateSearchScope,
    updateWorkspaceUiState,
    workspaceScope,
  ]);

  function selectSession(sessionId) {
    const targetScope = workspaceScope;
    const scopeSessions = ensureMessagesState(
      chatMessagesStateRef.current[targetScope],
      targetScope
    );
    const nextSession = scopeSessions.sessions.find(
      (session) => session.id === sessionId
    );

    if (!nextSession) {
      return;
    }

    sessionJustResetRef.current[targetScope] = !getSessionConversationId(nextSession);
    updateMessagesState(targetScope, (current) => ({
      ...ensureMessagesState(current, targetScope),
      activeSessionId: sessionId,
    }));
    updateActiveQueryState(targetScope, () => ({
      ...buildInitialActiveQueryState(),
      activeConversationId: getSessionConversationId(nextSession),
    }));
    updateActiveDocumentId(targetScope, deriveSessionDocumentId(nextSession));
    updateWorkspaceUiState(targetScope, (current) => ({
      ...current,
      status: "READY",
      phaseLabel: "Assistant ready",
    }));
  }

  async function renameCurrentSession(sessionId, title) {
    const targetScope = workspaceScope;
    const scopeSessions = ensureMessagesState(
      chatMessagesStateRef.current[targetScope],
      targetScope
    );
    const session = scopeSessions.sessions.find((item) => item.id === sessionId);
    const nextTitle = title.trim();

    if (!nextTitle) {
      return false;
    }

    updateMessagesState(targetScope, (current) =>
      fromServiceState(
        renameSession(
          toServiceState(
            current,
            getScopeValue(
              localDocumentStateRef.current,
              targetScope,
              buildInitialDocumentState
            ),
            {
              activeDocumentId: activeDocumentIdRef.current[targetScope] || "",
              searchScope: searchScopeRef.current[targetScope] || targetScope,
            },
            targetScope
          ),
          sessionId,
          nextTitle
        ),
        targetScope
      )
    );

    if (!token || isLocalSession(session) || !session?.conversationId) {
      return true;
    }

    try {
      await renameChatConversation(session.conversationId, nextTitle, token);
      return true;
    } catch (error) {
      pushToast(
        getPolicyErrorMessage(error, "Unable to rename this chat right now."),
        "error"
      );
      return false;
    }
  }

  async function deleteCurrentSession(sessionId) {
    const targetScope = workspaceScope;
    const scopeSessions = ensureMessagesState(
      chatMessagesStateRef.current[targetScope],
      targetScope
    );
    const session = scopeSessions.sessions.find((item) => item.id === sessionId);
    const nextState = deleteSession(
      toServiceState(
        scopeSessions,
        getScopeValue(
          localDocumentStateRef.current,
          targetScope,
          buildInitialDocumentState
        ),
        {
          activeDocumentId: activeDocumentIdRef.current[targetScope] || "",
          searchScope: searchScopeRef.current[targetScope] || targetScope,
        },
        targetScope
      ),
      sessionId
    );
    const nextActiveSession =
      nextState.sessions.find((item) => item.id === nextState.activeSessionId) ||
      nextState.sessions[0];

    sessionJustResetRef.current[targetScope] = !getSessionConversationId(nextActiveSession);
    updateMessagesState(targetScope, fromServiceState(nextState, targetScope));
    updateActiveQueryState(targetScope, () => ({
      ...buildInitialActiveQueryState(),
      activeConversationId: getSessionConversationId(nextActiveSession),
    }));
    updateActiveDocumentId(
      targetScope,
      deriveSessionDocumentId(nextActiveSession)
    );
    updateWorkspaceUiState(targetScope, (current) => ({
      ...current,
      status: "READY",
      phaseLabel: "Assistant ready",
    }));

    if (!token || isLocalSession(session) || !session?.conversationId) {
      return true;
    }

    try {
      await deleteChatConversation(session.conversationId, token);
      return true;
    } catch (error) {
      pushToast(
        getPolicyErrorMessage(error, "Unable to delete this chat right now."),
        "error"
      );
      return false;
    }
  }

  function handleUploadComplete(document, options = {}) {
    const targetScope = workspaceScope;

    updateDocumentState(targetScope, (current) => {
      const nextState = addUploadedDocument(
        {
          uploadedDocuments: current.uploadedDocuments,
          dismissedDocumentIds: current.dismissedDocumentIds,
        },
        document
      );

      return {
        uploadedDocuments: nextState.uploadedDocuments,
        dismissedDocumentIds: nextState.dismissedDocumentIds,
      };
    });
    updateActiveDocumentId(targetScope, document.documentId || "");
    updateSearchScope(
      targetScope,
      options.scope || (document.temporary ? "my-document" : targetScope)
    );
    pushToast(
      options.message ||
        `${document.name} uploaded successfully and is processing in the background.`
    );
  }

  async function runDocumentAction(action, document, options = {}) {
    if (!token || !document?.isActionable) {
      return false;
    }

    const actionId = getNormalizedBackendDocumentId(document);

    if (actionId === null) {
      pushToast("Invalid document ID.", "error");
      return false;
    }

    setDocumentActionState((current) => ({
      ...current,
      [actionId]: action,
    }));

    try {
      let result;

      if (action === "delete") {
        result = await deleteDocumentRecord(actionId, token);
        setServerDocuments((current) => removeDocumentFromList(current, document));
        setLocalDocumentStateByScope((current) =>
          WORKSPACE_SCOPES.reduce(
            (next, scope) =>
              updateScopeMap(
                next,
                scope,
                (scopeState) => ({
                  ...scopeState,
                  uploadedDocuments: removeDocumentFromList(
                    scopeState.uploadedDocuments,
                    document
                  ),
                }),
                buildInitialDocumentState
              ),
            current
          )
        );
      } else if (action === "reindex") {
        result = await reindexDocumentRecord(actionId, token);

        if (result?.document) {
          setServerDocuments((current) => mergeDocumentList(current, result.document));
        }
      } else if (action === "update") {
        result = await updateDocumentRecordFile(actionId, options.file, token);

        if (result?.document) {
          setServerDocuments((current) => mergeDocumentList(current, result.document));
          setLocalDocumentStateByScope((current) =>
            WORKSPACE_SCOPES.reduce(
              (next, scope) =>
                updateScopeMap(
                  next,
                  scope,
                  (scopeState) => ({
                    ...scopeState,
                    uploadedDocuments: mergeDocumentList(
                      scopeState.uploadedDocuments,
                      result.document
                    ),
                  }),
                  buildInitialDocumentState
                ),
              current
            )
          );
        }
      } else {
        return false;
      }

      const fallbackMessage =
        action === "delete"
          ? `${document.name} deleted successfully.`
          : action === "reindex"
            ? `${document.name} reindex started successfully.`
            : `${document.name} replacement uploaded successfully.`;
      pushToast(result?.message || fallbackMessage);
      return result;
    } catch (error) {
      const message = getPolicyErrorMessage(
        error,
        "Unable to complete that document action."
      );
      pushToast(message, "error");
      throw new Error(message);
    } finally {
      setDocumentActionState((current) => {
        const nextState = { ...current };
        delete nextState[actionId];
        return nextState;
      });
    }
  }

  const setSearchValue = useCallback(
    (value) => updateSearchValue(workspaceScope, value),
    [updateSearchValue, workspaceScope]
  );

  const setHistorySearch = useCallback(
    (value) => updateHistorySearch(workspaceScope, value),
    [updateHistorySearch, workspaceScope]
  );

  const setSearchScopeForActiveWorkspace = useCallback(
    (value) => updateSearchScope(workspaceScope, value),
    [updateSearchScope, workspaceScope]
  );

  const setServiceMode = useCallback((value) => {
    const nextScope = normalizeSessionScope(value, DEFAULT_WORKSPACE_SCOPE);
    setWorkspaceScope(nextScope);
  }, []);

  const selectDocument = useCallback(
    (documentId) => updateActiveDocumentId(workspaceScope, documentId),
    [updateActiveDocumentId, workspaceScope]
  );

  const retryWorkspaceSync = useCallback(async () => {
    logComponentEvent("workspace sync retry requested", {
      scope: workspaceScope,
    });
    await refreshDocuments();
    await refreshHistory({ silent: false, targetScope: workspaceScope });
  }, [refreshDocuments, refreshHistory, workspaceScope]);

  return {
    activeDocument,
    activeDocumentId,
    activeQueryState,
    activeSession,
    busy,
    chatMessagesState,
    documentActionState,
    documents,
    filteredDocuments,
    filteredMessages,
    hydrated,
    historySearch,
    historySyncState,
    scopeSessionCounts,
    searchScope,
    searchValue,
    serviceMode: workspaceScope,
    sessions,
    statusLabel,
    toasts,
    workspaceReady,
    workspaceScope,
    workspaceUiState,
    deleteSession: deleteCurrentSession,
    handleUploadComplete,
    pushToast,
    renameSession: renameCurrentSession,
    runDocumentAction,
    selectDocument,
    selectSession,
    sendMessage,
    setHistorySearch,
    setSearchScope: setSearchScopeForActiveWorkspace,
    setSearchValue,
    setServiceMode,
    startNewChat,
    notifyInputBlur,
    notifyInputFocus,
    retryWorkspaceSync,
  };
}
