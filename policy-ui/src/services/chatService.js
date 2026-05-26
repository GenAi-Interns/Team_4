export const CHAT_STORAGE_PREFIX = "policygpt-chat-state";
export const WORKSPACE_SCOPES = ["personal", "company", "hybrid"];
export const DEFAULT_WORKSPACE_SCOPE = "company";
const LEGACY_SCOPED_CHAT_PREFIXES = WORKSPACE_SCOPES.map(
  (scope) => `${CHAT_STORAGE_PREFIX}:${scope}:`
);
const LEGACY_STORAGE_KEYS = new Set(["policygpt-sidebar-collapsed"]);

function isWorkspaceScope(value) {
  return WORKSPACE_SCOPES.includes(String(value || "").trim().toLowerCase());
}

export function normalizeSessionScope(value, fallback = DEFAULT_WORKSPACE_SCOPE) {
  const normalized = String(value || "").trim().toLowerCase();
  return isWorkspaceScope(normalized) ? normalized : fallback;
}

function resolveScopeOption(options, fallback = DEFAULT_WORKSPACE_SCOPE) {
  if (typeof options === "string") {
    return normalizeSessionScope(options, fallback);
  }

  if (options && typeof options === "object") {
    return normalizeSessionScope(options.scope, fallback);
  }

  return fallback;
}

function buildScopeMeta(scope, candidate = {}) {
  return {
    activeDocumentId: String(candidate?.activeDocumentId || "").trim(),
    searchScope:
      String(candidate?.searchScope || "").trim().toLowerCase() ||
      normalizeSessionScope(scope),
  };
}

function normalizePositiveInteger(value) {
  const normalized = Number(value);
  return Number.isFinite(normalized) && normalized > 0
    ? Math.floor(normalized)
    : null;
}

function normalizeStringArray(values) {
  if (!Array.isArray(values)) {
    return [];
  }

  return values
    .map((value) => String(value || "").trim())
    .filter(Boolean);
}

function normalizeSourcesArray(values) {
  if (!Array.isArray(values)) {
    return [];
  }

  return values.reduce((accumulator, value) => {
    if (typeof value === "string") {
      const normalized = value.trim();

      if (normalized) {
        accumulator.push(normalized);
      }

      return accumulator;
    }

    if (value && typeof value === "object") {
      const label =
        value.line ||
        value.label ||
        value.document_name ||
        value.documentName ||
        value.title ||
        value.name ||
        value.source ||
        "";

      if (!label && !value.document_id && !value.documentId) {
        return accumulator;
      }

      accumulator.push({
        ...value,
        line: label,
      });
    }

    return accumulator;
  }, []);
}

function normalizeHighlightBoxes(boxes) {
  if (!Array.isArray(boxes)) {
    return [];
  }

  return boxes.reduce((accumulator, box) => {
    const left = Number(box?.left);
    const top = Number(box?.top);
    const width = Number(box?.width);
    const height = Number(box?.height);

    if ([left, top, width, height].every(Number.isFinite)) {
      accumulator.push({ left, top, width, height });
    }

    return accumulator;
  }, []);
}

function getSourceDisplayText(source) {
  if (typeof source === "string") {
    return source.split(/[\\/]/).pop() || source;
  }

  if (source && typeof source === "object") {
    const documentName =
      source.document_name ||
      source.documentName ||
      source.title ||
      source.name ||
      source.line ||
      source.source ||
      "";

    if (documentName) {
      return String(documentName).split(/[\\/]/).pop() || String(documentName);
    }
  }

  return "";
}

function uniqueId(prefix) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function createLocalSessionId() {
  return `local-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function createBackendConversationId() {
  return uniqueId("chat");
}

function withSortedSessions(sessions) {
  return sessions
    .slice()
    .sort(
      (left, right) =>
        new Date(right.updatedAt).getTime() - new Date(left.updatedAt).getTime()
    );
}

export function getChatStorageKey(user) {
  const userKey = user?.employee_id || user?.username || "anonymous";
  return `${CHAT_STORAGE_PREFIX}:${userKey}`;
}

export function getSessionTitleFromText(value) {
  const text = (value || "").replace(/\s+/g, " ").trim();

  if (!text) {
    return "New chat";
  }

  return text.length > 48 ? `${text.slice(0, 48).trim()}...` : text;
}

export function createChatMessage({
  id,
  role,
  content = "",
  timestamp,
  sources = [],
  documentName = "",
  documentId = "",
  pageNumber = null,
  highlightedPdfPath = "",
  sourceLink = "",
  highlightBoxes = [],
  status = "complete",
  scope = DEFAULT_WORKSPACE_SCOPE,
}) {
  return {
    id: id || uniqueId("msg"),
    role,
    content,
    timestamp: timestamp || new Date().toISOString(),
    sources,
    documentName,
    documentId,
    pageNumber,
    highlightedPdfPath,
    sourceLink,
    highlightBoxes,
    status,
    scope: String(scope || DEFAULT_WORKSPACE_SCOPE).trim().toLowerCase(),
  };
}

function isLegacyScopedChatStorageKey(key) {
  return LEGACY_SCOPED_CHAT_PREFIXES.some((prefix) => key.startsWith(prefix));
}

function listLegacyChatStorageKeys(storage) {
  if (!storage) {
    return [];
  }

  const keys = [];

  for (let index = 0; index < storage.length; index += 1) {
    const key = storage.key(index);

    if (!key) {
      continue;
    }

    if (isLegacyScopedChatStorageKey(key) || LEGACY_STORAGE_KEYS.has(key)) {
      keys.push(key);
    }
  }

  return keys;
}

function cleanupLegacyChatStorage(storage) {
  if (!storage) {
    return [];
  }

  const removedKeys = listLegacyChatStorageKeys(storage);

  removedKeys.forEach((key) => {
    storage.removeItem(key);
  });

  return removedKeys;
}

function isQuotaExceededError(error) {
  if (!error) {
    return false;
  }

  return (
    error?.name === "QuotaExceededError" ||
    error?.code === 22 ||
    error?.code === 1014
  );
}

export function createChatSession(overrides = {}, scopeFallback = DEFAULT_WORKSPACE_SCOPE) {
  const now = new Date().toISOString();
  const conversationId = overrides.conversationId || overrides.conversation_id || overrides.id || uniqueId("chat");
  const createdAt = overrides.createdAt || overrides.created_at || now;
  const updatedAt = overrides.updatedAt || overrides.last_updated || overrides.updated_at || now;
  const scope = normalizeSessionScope(overrides.scope, scopeFallback);

  return {
    id: conversationId,
    conversationId,
    conversation_id: conversationId,
    title: overrides.title || "New chat",
    createdAt,
    created_at: createdAt,
    updatedAt,
    last_updated: updatedAt,
    messages: overrides.messages || [],
    source: overrides.source || "local",
    scope,
  };
}

export function createLocalChatSession(overrides = {}, scopeFallback = DEFAULT_WORKSPACE_SCOPE) {
  const now = new Date().toISOString();
  const sessionId = overrides.id || createLocalSessionId();
  const createdAt = overrides.createdAt || overrides.created_at || now;
  const updatedAt = overrides.updatedAt || overrides.last_updated || overrides.updated_at || now;
  const conversationId = overrides.conversationId || overrides.conversation_id || "";
  const scope = normalizeSessionScope(overrides.scope, scopeFallback);

  return {
    id: sessionId,
    conversationId,
    conversation_id: conversationId,
    title: overrides.title || "New chat",
    createdAt,
    created_at: createdAt,
    updatedAt,
    last_updated: updatedAt,
    messages: overrides.messages || [],
    source: "local",
    scope,
  };
}

export function createInitialChatState(options = {}) {
  const scope = resolveScopeOption(options);
  const session = createLocalChatSession({ scope }, scope);

  return {
    sessions: [session],
    activeSessionId: session.id,
    uploadedDocuments: [],
    dismissedDocumentIds: [],
    historyHydrated: false,
    meta: buildScopeMeta(scope),
  };
}

export function createEmptyScope(scope = DEFAULT_WORKSPACE_SCOPE) {
  return createInitialChatState({ scope });
}

export function createDefaultScopeState() {
  return Object.fromEntries(
    WORKSPACE_SCOPES.map((scope) => [
      scope,
      {
        ...createEmptyScope(scope),
        meta: buildScopeMeta(scope),
      },
    ])
  );
}

export const DEFAULT_SCOPE_STATE = Object.freeze(createDefaultScopeState());

function normalizeMessageRecord(message, fallbackScope = DEFAULT_WORKSPACE_SCOPE) {
  const scope = normalizeSessionScope(message?.scope, fallbackScope);

  return createChatMessage({
    ...message,
    content: String(message?.content || ""),
    timestamp: message?.timestamp || message?.created_at || new Date().toISOString(),
    sources: normalizeSourcesArray(message?.sources),
    documentName: String(message?.documentName || ""),
    documentId: String(message?.documentId || ""),
    pageNumber: normalizePositiveInteger(message?.pageNumber),
    highlightedPdfPath: String(message?.highlightedPdfPath || ""),
    sourceLink: String(message?.sourceLink || ""),
    highlightBoxes: normalizeHighlightBoxes(message?.highlightBoxes),
    status: String(message?.status || "complete"),
    scope,
  });
}

function normalizeSessionRecord(session, fallbackScope = DEFAULT_WORKSPACE_SCOPE) {
  const scope = normalizeSessionScope(session?.scope, fallbackScope);
  const normalizedSession =
    session?.source === "local" || String(session?.id || "").startsWith("local-")
      ? createLocalChatSession(session, scope)
      : createChatSession(session, scope);

  return {
    ...normalizedSession,
    id:
      normalizedSession.id ||
      session?.id ||
      session?.conversationId ||
      session?.conversation_id ||
      uniqueId("chat"),
    conversationId:
      normalizedSession.conversationId ||
      session?.conversationId ||
      session?.conversation_id ||
      "",
    conversation_id:
      normalizedSession.conversation_id ||
      session?.conversation_id ||
      session?.conversationId ||
      "",
    title: String(normalizedSession.title || session?.title || "New chat").trim() || "New chat",
    messages: Array.isArray(session?.messages)
      ? session.messages.map((message) => normalizeMessageRecord(message, scope))
      : [],
    scope,
  };
}

function normalizeUploadedDocuments(documents) {
  return Array.isArray(documents) ? documents.filter(Boolean) : [];
}

function normalizeDismissedDocumentIds(documentIds) {
  return normalizeStringArray(documentIds);
}

function buildScopedStatePayload(scopedState, activeScope = DEFAULT_WORKSPACE_SCOPE) {
  const normalizedActiveScope = normalizeSessionScope(
    activeScope,
    DEFAULT_WORKSPACE_SCOPE
  );

  return {
    version: 2,
    activeScope: normalizedActiveScope,
    scopes: Object.fromEntries(
      WORKSPACE_SCOPES.map((scope) => [
        scope,
        normalizeScopedScopeState(scopedState?.[scope], scope),
      ])
    ),
  };
}

function buildEmptyStateFromParsed(parsed, scope = DEFAULT_WORKSPACE_SCOPE) {
  const initialState = createInitialChatState({ scope });

  return {
    ...initialState,
    uploadedDocuments: normalizeUploadedDocuments(parsed?.uploadedDocuments),
    dismissedDocumentIds: normalizeDismissedDocumentIds(
      parsed?.dismissedDocumentIds
    ),
    historyHydrated: Boolean(parsed?.historyHydrated),
    meta: buildScopeMeta(scope, parsed?.meta),
  };
}

function migrateLegacyFlatState(parsed, fallbackScope = DEFAULT_WORKSPACE_SCOPE) {
  const scope = normalizeSessionScope(
    parsed?.scope || parsed?.meta?.searchScope,
    fallbackScope
  );
  const messages = Array.isArray(parsed?.messages)
    ? parsed.messages.map((message) => normalizeMessageRecord(message, scope))
    : [];

  if (!messages.length) {
    return buildEmptyStateFromParsed(parsed, scope);
  }

  const firstUserMessage = messages.find((message) => message.role === "user");
  const createdAt =
    parsed?.createdAt ||
    parsed?.created_at ||
    messages[0]?.timestamp ||
    new Date().toISOString();
  const updatedAt =
    parsed?.updatedAt ||
    parsed?.last_updated ||
    messages[messages.length - 1]?.timestamp ||
    createdAt;
  const conversationId =
    parsed?.conversationId || parsed?.conversation_id || parsed?.id || "";
  const sessionBase = conversationId
    ? createChatSession(
        {
          ...parsed,
          id: conversationId,
          conversationId,
          conversation_id: conversationId,
          createdAt,
          created_at: createdAt,
          updatedAt,
          last_updated: updatedAt,
          source: parsed?.source || "history",
          scope,
        },
        scope
      )
    : createLocalChatSession(
        {
          ...parsed,
          createdAt,
          created_at: createdAt,
          updatedAt,
          last_updated: updatedAt,
          scope,
        },
        scope
      );
  const session = {
    ...sessionBase,
    title:
      String(parsed?.title || "").trim() ||
      getSessionTitleFromText(firstUserMessage?.content || messages[0]?.content || ""),
    messages,
  };

  return {
    sessions: [session],
    activeSessionId: session.id,
    uploadedDocuments: normalizeUploadedDocuments(parsed?.uploadedDocuments),
    dismissedDocumentIds: normalizeDismissedDocumentIds(parsed?.dismissedDocumentIds),
    historyHydrated: Boolean(parsed?.historyHydrated),
    meta: buildScopeMeta(scope, parsed?.meta),
  };
}

function getScopedStateCandidate(parsed) {
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return null;
  }

  if (parsed?.scopes && typeof parsed.scopes === "object") {
    return parsed.scopes;
  }

  const hasDirectScopes = WORKSPACE_SCOPES.some(
    (scope) => parsed?.[scope] && typeof parsed[scope] === "object"
  );

  if (!hasDirectScopes) {
    return null;
  }

  return Object.fromEntries(
    WORKSPACE_SCOPES.map((scope) => [scope, parsed?.[scope]])
  );
}

function normalizeState(parsed, fallbackScope = DEFAULT_WORKSPACE_SCOPE) {
  const scope = normalizeSessionScope(
    parsed?.scope || parsed?.meta?.searchScope,
    fallbackScope
  );

  if (!parsed || typeof parsed !== "object") {
    return createInitialChatState({ scope });
  }

  if (!Array.isArray(parsed.sessions) || parsed.sessions.length === 0) {
    if (Array.isArray(parsed.messages) && parsed.messages.length > 0) {
      return migrateLegacyFlatState(parsed, scope);
    }

    return buildEmptyStateFromParsed(parsed, scope);
  }

  const sessions = withSortedSessions(
    parsed.sessions.filter(Boolean).map((session) =>
      normalizeSessionRecord(session, scope)
    )
  );

  if (!sessions.length) {
    return buildEmptyStateFromParsed(parsed, scope);
  }

  const activeSessionId =
    sessions.find((session) => session.id === parsed.activeSessionId)?.id ||
    sessions[0].id;

  return {
    sessions,
    activeSessionId,
    uploadedDocuments: normalizeUploadedDocuments(parsed?.uploadedDocuments),
    dismissedDocumentIds: normalizeDismissedDocumentIds(
      parsed?.dismissedDocumentIds
    ),
    historyHydrated: Boolean(parsed.historyHydrated),
    meta: buildScopeMeta(
      sessions[0]?.scope || scope,
      parsed?.meta
    ),
  };
}

export function loadChatState(user) {
  const storageKey = getChatStorageKey(user);
  const raw = localStorage.getItem(storageKey);

  if (!raw) {
    return createInitialChatState();
  }

  try {
    const parsed = JSON.parse(raw);
    const scopedState = getScopedStateCandidate(parsed);

    if (scopedState) {
      const activeScope = normalizeSessionScope(
        parsed?.activeScope,
        DEFAULT_WORKSPACE_SCOPE
      );
      const activeScopeState =
        scopedState?.[activeScope] ||
        scopedState?.[DEFAULT_WORKSPACE_SCOPE] ||
        scopedState?.personal ||
        scopedState?.hybrid;

      return normalizeState(activeScopeState, activeScope);
    }

    return normalizeState(parsed);
  } catch (error) {
    console.warn("Clearing invalid workspace chat state.", error);
    localStorage.removeItem(storageKey);
    return createInitialChatState();
  }
}

export function saveChatState(user, state) {
  localStorage.setItem(getChatStorageKey(user), JSON.stringify(state));
}

export function ensureActiveSession(state) {
  const fallbackScope = normalizeSessionScope(
    state?.meta?.searchScope || state?.sessions?.[0]?.scope,
    DEFAULT_WORKSPACE_SCOPE
  );
  const sessions = withSortedSessions(
    Array.isArray(state?.sessions)
      ? state.sessions.filter(Boolean).map((session) =>
          normalizeSessionRecord(session, fallbackScope)
        )
      : []
  );

  if (!sessions.length) {
    return buildEmptyStateFromParsed(state, fallbackScope);
  }

  const activeSessionId = sessions.some(
    (session) => session.id === state?.activeSessionId
  )
    ? state.activeSessionId
    : sessions[0].id;

  return {
    sessions,
    activeSessionId,
    uploadedDocuments: normalizeUploadedDocuments(state?.uploadedDocuments),
    dismissedDocumentIds: normalizeDismissedDocumentIds(
      state?.dismissedDocumentIds
    ),
    historyHydrated: Boolean(state?.historyHydrated),
    meta: buildScopeMeta(fallbackScope, state?.meta),
  };
}

export function createNewSessionState(state) {
  const safeState = ensureActiveSession(state);
  const scope = resolveScopeOption(
    safeState?.meta,
    safeState?.sessions?.[0]?.scope || DEFAULT_WORKSPACE_SCOPE
  );
  const session = createLocalChatSession({ scope }, scope);

  return {
    ...safeState,
    sessions: withSortedSessions([session, ...(safeState.sessions || [])]),
    activeSessionId: session.id,
    meta: {
      ...buildScopeMeta(scope, safeState?.meta),
      activeDocumentId: "",
    },
  };
}

export function promoteSessionToConversation(state, sessionId, conversationId) {
  const safeState = ensureActiveSession(state);

  if (!conversationId) {
    return safeState;
  }

  const targetSession = safeState.sessions.find((session) => session.id === sessionId);

  if (!targetSession) {
    return safeState;
  }

  const nextSessionId = targetSession.id === conversationId ? targetSession.id : conversationId;
  const duplicateSession = safeState.sessions.find(
    (session) => session.id === nextSessionId && session.id !== targetSession.id
  );

  const sessions = withSortedSessions(
    safeState.sessions
      .filter((session) => session.id !== duplicateSession?.id)
      .map((session) => {
        if (session.id !== sessionId) {
          return session;
        }

        return createChatSession({
          ...session,
          id: nextSessionId,
          conversationId,
          conversation_id: conversationId,
          source: "history",
          scope: session.scope || duplicateSession?.scope || DEFAULT_WORKSPACE_SCOPE,
        });
      })
  );

  return {
    ...safeState,
    sessions,
    activeSessionId:
      safeState.activeSessionId === sessionId ? nextSessionId : safeState.activeSessionId,
  };
}

export function renameSession(state, sessionId, title) {
  const safeState = ensureActiveSession(state);
  const nextTitle = getSessionTitleFromText(title);

  return {
    ...safeState,
    sessions: safeState.sessions.map((session) =>
      session.id === sessionId
        ? {
            ...session,
            title: nextTitle,
            updatedAt: new Date().toISOString(),
            last_updated: new Date().toISOString(),
          }
        : session
    ),
  };
}

function sessionHasInFlightMessages(session) {
  return (session?.messages || []).some(
    (message) =>
      message.role === "assistant" &&
      !["complete", "error"].includes(message.status || "complete")
  );
}

export function deleteSession(state, sessionId) {
  const safeState = ensureActiveSession(state);
  const fallbackScope =
    safeState?.sessions?.[0]?.scope ||
    safeState?.meta?.searchScope ||
    DEFAULT_WORKSPACE_SCOPE;
  const sessions = safeState.sessions.filter((session) => session.id !== sessionId);

  if (!sessions.length) {
    return buildEmptyStateFromParsed(safeState, fallbackScope);
  }

  return {
    ...safeState,
    sessions: withSortedSessions(sessions),
    activeSessionId:
      safeState.activeSessionId === sessionId ? sessions[0].id : safeState.activeSessionId,
  };
}

export function updateSession(state, sessionId, updater) {
  const safeState = ensureActiveSession(state);
  const sessions = safeState.sessions.map((session) => {
    if (session.id !== sessionId) {
      return session;
    }

    const updated = updater(session);
    const updatedAt = updated.updatedAt || updated.last_updated || new Date().toISOString();

    return {
      ...updated,
      updatedAt,
      last_updated: updatedAt,
    };
  });

  return {
    ...safeState,
    sessions: withSortedSessions(sessions),
  };
}

export function appendMessages(state, sessionId, messages) {
  return updateSession(state, sessionId, (session) => {
    const nextMessages = [...session.messages, ...messages];
    const firstUserMessage = nextMessages.find((message) => message.role === "user");

    return {
      ...session,
      messages: nextMessages,
      title:
        session.title === "New chat" && firstUserMessage
          ? getSessionTitleFromText(firstUserMessage.content)
          : session.title,
      updatedAt:
        messages[messages.length - 1]?.timestamp || new Date().toISOString(),
    };
  });
}

export function updateMessage(state, sessionId, messageId, updater) {
  return updateSession(state, sessionId, (session) => ({
    ...session,
    messages: session.messages.map((message) =>
      message.id === messageId ? { ...message, ...updater(message) } : message
    ),
  }));
}

export function addUploadedDocument(state, documentOrFileName) {
  const safeState = ensureActiveSession(state);
  const now = new Date().toISOString();
  const normalized =
    typeof documentOrFileName === "string"
      ? {
          id: `upload:${documentOrFileName.toLowerCase()}`,
          documentId: documentOrFileName,
          name: documentOrFileName,
          origin: "upload",
          status: "ready",
          addedAt: now,
          lastReferencedAt: now,
        }
      : {
          id:
            documentOrFileName.backendDocumentId ??
            documentOrFileName.id ??
            `upload:${(documentOrFileName.name || documentOrFileName.filename || "document").toLowerCase()}`,
          backendDocumentId: documentOrFileName.backendDocumentId ?? null,
          documentId:
            documentOrFileName.documentId ||
            documentOrFileName.filename ||
            documentOrFileName.name ||
            "",
          name: documentOrFileName.name || documentOrFileName.filename || "Document",
          origin: documentOrFileName.origin || "upload",
          status: documentOrFileName.status || "ready",
          chunkCount: documentOrFileName.chunkCount,
          temporary: Boolean(documentOrFileName.temporary),
          isActionable: Boolean(documentOrFileName.isActionable),
          scopeLabel: documentOrFileName.scopeLabel || "",
          addedAt: documentOrFileName.addedAt || now,
          lastReferencedAt: documentOrFileName.lastReferencedAt || now,
        };

  return {
    ...safeState,
    uploadedDocuments: [
      normalized,
      ...safeState.uploadedDocuments.filter(
        (document) => document.id !== normalized.id
      ),
    ],
  };
}

export function dismissDocument(state, documentId) {
  const safeState = ensureActiveSession(state);
  return {
    ...safeState,
    dismissedDocumentIds: Array.from(
      new Set([...(safeState.dismissedDocumentIds || []), documentId])
    ),
  };
}

export function hydrateServerHistory(state, historyItems, options = {}) {
  const safeState = ensureActiveSession(state);
  const fallbackScope = normalizeSessionScope(
    options.scope,
    safeState?.sessions?.[0]?.scope ||
      safeState?.meta?.searchScope ||
      DEFAULT_WORKSPACE_SCOPE
  );
  const protectedConversationIds = new Set(
    [
      options.protectedConversationId,
      ...(Array.isArray(options.protectedConversationIds)
        ? options.protectedConversationIds
        : []),
    ].filter(Boolean)
  );
  const serverGroups = new Map();

  (historyItems || []).forEach((item) => {
    const conversationId = item.conversation_id || `legacy:${item.id}`;
    const existing = serverGroups.get(conversationId) || {
      id: conversationId,
      title: getSessionTitleFromText(item.conversation_title || item.question || "Recent history"),
      createdAt: item.created_at,
      updatedAt: item.created_at,
      messages: [],
      source: "history",
      scope: fallbackScope,
    };

    existing.title = getSessionTitleFromText(
      item.conversation_title || existing.title || item.question || "Recent history"
    );
    existing.updatedAt = item.created_at || existing.updatedAt;
    existing.messages.push(
      createChatMessage({
        id: `history-user-${item.id}`,
        role: "user",
        content: item.question,
        timestamp: item.created_at,
      }),
      createChatMessage({
        id: `history-assistant-${item.id}`,
        role: "assistant",
        content: item.answer,
        timestamp: item.created_at,
        sources: item.sources || (item.document_name ? [item.document_name] : []),
        documentName: item.document_name || "",
        pageNumber: item.page_number || null,
        highlightedPdfPath: item.highlighted_pdf_path || "",
        highlightBoxes: item.highlight_boxes || [],
        sourceLink: item.source_link || "",
      })
    );

    serverGroups.set(conversationId, existing);
  });

  const serverSessions = Array.from(serverGroups.values()).map((session) =>
    createChatSession({
      ...session,
      conversationId: session.id,
      source: "history",
      scope: session.scope || fallbackScope,
    })
  );

  const serverIds = new Set(serverSessions.map((session) => session.id));
  const mergedSessions = [
    ...serverSessions.map((serverSession) => {
      const localSession = safeState.sessions.find(
        (session) =>
          session.id === serverSession.id || session.conversationId === serverSession.id
      );

      if (!localSession) {
        return serverSession;
      }

      if (
        protectedConversationIds.has(localSession.id) ||
        protectedConversationIds.has(localSession.conversationId)
      ) {
        return localSession;
      }

      const shouldKeepLocalMessages =
        sessionHasInFlightMessages(localSession) ||
        (localSession.source === "local" &&
          localSession.messages.length >= serverSession.messages.length);

      return createChatSession({
        ...localSession,
        ...serverSession,
        id:
          shouldKeepLocalMessages && localSession.source === "local"
            ? localSession.id
            : serverSession.id,
        conversationId: serverSession.id,
        conversation_id: serverSession.id,
        title: serverSession.title || localSession.title,
        messages: shouldKeepLocalMessages ? localSession.messages : serverSession.messages,
        source: shouldKeepLocalMessages ? localSession.source : "history",
        scope: localSession.scope || serverSession.scope || fallbackScope,
      });
    }),
    ...safeState.sessions.filter(
      (session) => !serverIds.has(session.id) && !serverIds.has(session.conversationId)
    ),
  ];

  const sessions = withSortedSessions(
    mergedSessions.length ? mergedSessions : safeState.sessions
  );
  const activeSessionId =
    sessions.find((session) => session.id === safeState.activeSessionId)?.id ||
    sessions[0]?.id ||
    "";

  return {
    ...safeState,
    sessions,
    activeSessionId,
    historyHydrated: true,
    meta: buildScopeMeta(fallbackScope, safeState?.meta),
  };
}

export function searchSessions(sessions, term) {
  const safeSessions = Array.isArray(sessions) ? sessions : [];
  const query = (term || "").trim().toLowerCase();

  if (!query) {
    return safeSessions;
  }

  return safeSessions.filter((session) => {
    const text = [
      session?.title,
      ...((session?.messages || []).map((message) => message?.content || "")),
    ]
      .join(" ")
      .toLowerCase();

    return text.includes(query);
  });
}

export function getSessionPreview(session) {
  const firstAssistantMessage = (session?.messages || []).find(
    (message) => message.role === "assistant" && message.content
  );

  const previewText =
    firstAssistantMessage?.content ||
    (session?.messages || []).find((message) => message.role === "user")?.content ||
    "Start a new conversation.";

  return previewText.length > 88
    ? `${previewText.slice(0, 88).trim()}...`
    : previewText;
}

export function getFirstQuestionPreview(session) {
  const firstUserMessage = (session?.messages || []).find((message) => message.role === "user");
  const previewText = firstUserMessage?.content || session?.title || "New chat";

  return previewText.length > 72
    ? `${previewText.slice(0, 72).trim()}...`
    : previewText;
}

export function getSessionContextLabel(session) {
  const contextMessage = [...(session?.messages || [])]
    .reverse()
    .find(
      (message) =>
        message.documentName ||
        message.documentId ||
        (Array.isArray(message.sources) && message.sources.length > 0)
    );

  if (!contextMessage) {
    return "";
  }

  return (
    contextMessage.documentName ||
    getSourceDisplayText(contextMessage.sources?.[0]) ||
    contextMessage.documentId ||
    ""
  );
}

export function getDocumentInventory(state) {
  const documents = new Map();
  const safeState = ensureActiveSession(state);

  (safeState.uploadedDocuments || []).forEach((document) => {
    documents.set(document.id, {
      ...document,
      pageNumber: null,
      references: 0,
    });
  });

  (safeState.sessions || []).forEach((session) => {
    (session?.messages || []).forEach((message) => {
      const referencedNames = [
        ...(message.documentName ? [message.documentName] : []),
        ...(message.sources || []).map(getSourceDisplayText).filter(Boolean),
      ];

      referencedNames.forEach((name) => {
        const docName = name.split(/[\\/]/).pop();
        const docId = `reference:${docName.toLowerCase()}`;
        const existing = documents.get(docId);

        documents.set(docId, {
          id: docId,
          name: docName,
          origin: existing?.origin || "reference",
          documentId: existing?.documentId || docName,
          addedAt: existing?.addedAt || message.timestamp,
          lastReferencedAt: message.timestamp,
          pageNumber: message.pageNumber || existing?.pageNumber || null,
          references: (existing?.references || 0) + 1,
        });
      });
    });
  });

  return Array.from(documents.values())
    .filter(
      (document) => !(safeState.dismissedDocumentIds || []).includes(document.id)
    )
    .sort(
      (left, right) =>
        new Date(right.lastReferencedAt || right.addedAt).getTime() -
        new Date(left.lastReferencedAt || left.addedAt).getTime()
    );
}

export function loadAllPersistedChatStates() {
  if (typeof window === "undefined" || !window.localStorage) {
    return [];
  }

  const records = [];

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index);

    if (!key || !key.startsWith(`${CHAT_STORAGE_PREFIX}:`)) {
      continue;
    }

    if (isLegacyScopedChatStorageKey(key)) {
      continue;
    }

    try {
      const value = window.localStorage.getItem(key);
      const userKey = key.slice(`${CHAT_STORAGE_PREFIX}:`.length);
      const parsedValue = JSON.parse(value || "{}");
      const scopedCandidate = getScopedStateCandidate(parsedValue);
      const mergedState = scopedCandidate
        ? WORKSPACE_SCOPES.reduce(
            (aggregate, scope) => {
              const scopeState = normalizeState(scopedCandidate?.[scope], scope);

              return {
                ...aggregate,
                sessions: [...aggregate.sessions, ...scopeState.sessions],
                uploadedDocuments: [
                  ...aggregate.uploadedDocuments,
                  ...(scopeState.uploadedDocuments || []),
                ],
                dismissedDocumentIds: Array.from(
                  new Set([
                    ...aggregate.dismissedDocumentIds,
                    ...(scopeState.dismissedDocumentIds || []),
                  ])
                ),
                historyHydrated:
                  aggregate.historyHydrated || Boolean(scopeState.historyHydrated),
              };
            },
            {
              sessions: [],
              activeSessionId: "",
              uploadedDocuments: [],
              dismissedDocumentIds: [],
              historyHydrated: false,
              meta: buildScopeMeta(DEFAULT_WORKSPACE_SCOPE),
            }
          )
        : normalizeState(parsedValue);

      records.push({
        userKey,
        state: ensureActiveSession(mergedState),
      });
    } catch {
      // Ignore malformed local analytics records.
    }
  }

  return records;
}

export function createInitialScopedChatState(activeScope = DEFAULT_WORKSPACE_SCOPE) {
  return buildScopedStatePayload(createDefaultScopeState(), activeScope);
}

function normalizeScopedScopeState(candidate, scope) {
  const normalizedState = normalizeState(candidate, scope);

  return {
    ...normalizedState,
    meta: buildScopeMeta(scope, candidate?.meta),
  };
}

export function loadScopedChatState(user) {
  const storageKey = getChatStorageKey(user);
  const raw = localStorage.getItem(storageKey);

  if (!raw) {
    return createInitialScopedChatState();
  }

  try {
    const parsed = JSON.parse(raw);
    const scopedState = getScopedStateCandidate(parsed);

    if (scopedState) {
      return buildScopedStatePayload(scopedState, parsed?.activeScope);
    }

    const migrated = createDefaultScopeState();
    migrated[DEFAULT_WORKSPACE_SCOPE] = normalizeScopedScopeState(
      Array.isArray(parsed?.messages)
        ? migrateLegacyFlatState(parsed, DEFAULT_WORKSPACE_SCOPE)
        : parsed,
      DEFAULT_WORKSPACE_SCOPE
    );
    return buildScopedStatePayload(migrated, DEFAULT_WORKSPACE_SCOPE);
  } catch (error) {
    console.warn("Clearing invalid scoped workspace state.", error);
    localStorage.removeItem(storageKey);
    return createInitialScopedChatState();
  }
}

export function saveScopedChatState(user, state) {
  const scopedState = buildScopedStatePayload(
    state?.scopes || state,
    state?.activeScope || DEFAULT_WORKSPACE_SCOPE
  );
  const storageKey = getChatStorageKey(user);
  const serializedState = JSON.stringify(scopedState);

  try {
    localStorage.setItem(storageKey, serializedState);
  } catch (error) {
    if (!isQuotaExceededError(error)) {
      throw error;
    }

    const removedKeys = cleanupLegacyChatStorage(localStorage);

    try {
      localStorage.setItem(storageKey, serializedState);
    } catch (retryError) {
      console.warn("Unable to persist scoped workspace state.", {
        storageKey,
        removedKeys,
        message: retryError?.message || "Local storage quota exceeded.",
      });
    }
  }
}
