import API, { ensureArray, ensureObject, getApiData } from "./api";
import { getDocumentInventory, loadAllPersistedChatStates } from "./chatService";

const STOP_WORDS = new Set([
  "the",
  "a",
  "an",
  "and",
  "or",
  "to",
  "of",
  "for",
  "in",
  "on",
  "with",
  "about",
  "what",
  "how",
  "is",
  "are",
  "my",
  "our",
  "can",
  "does",
  "policy",
  "document",
]);

function groupByDay(items, key) {
  const grouped = new Map();

  items.forEach((item) => {
    const label = new Date(item[key] || Date.now()).toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
    });
    grouped.set(label, (grouped.get(label) || 0) + 1);
  });

  return Array.from(grouped.entries()).map(([label, value]) => ({ label, value }));
}

function rankWords(queries) {
  const counts = new Map();

  queries.forEach((query) => {
    query.content
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((word) => word && word.length > 2 && !STOP_WORDS.has(word))
      .forEach((word) => counts.set(word, (counts.get(word) || 0) + 1));
  });

  return Array.from(counts.entries())
    .sort((left, right) => right[1] - left[1])
    .slice(0, 6)
    .map(([topic, value]) => ({ topic, value }));
}

function buildUsers(records, requests) {
  const userMap = new Map();

  records.forEach(({ userKey, state }) => {
    const queries = state.sessions.flatMap((session) =>
      session.messages.filter((message) => message.role === "user")
    );
    const documents = getDocumentInventory(state);
    const lastActivity = [...queries, ...documents]
      .map((item) => item.timestamp || item.lastReferencedAt || item.addedAt)
      .filter(Boolean)
      .sort()
      .at(-1);

    userMap.set(userKey, {
      id: userKey,
      name: userKey,
      queries: queries.length,
      documents: documents.length,
      requests: requests.filter((request) => request.requesterId === userKey).length,
      lastActivity,
    });
  });

  requests.forEach((request) => {
    if (!userMap.has(request.requesterId)) {
      userMap.set(request.requesterId, {
        id: request.requesterId,
        name: request.requesterName || request.requesterId,
        queries: 0,
        documents: 0,
        requests: 1,
        lastActivity: request.updatedAt || request.createdAt,
      });
    }
  });

  return Array.from(userMap.values()).sort(
    (left, right) =>
      new Date(right.lastActivity || 0).getTime() - new Date(left.lastActivity || 0).getTime()
  );
}

function buildDocumentAnalyticsKey(document) {
  return [
    document?.id || "",
    document?.documentId || "",
    document?.status || "",
    document?.lastReferencedAt || document?.addedAt || "",
    document?.references || 0,
  ].join("|");
}

function buildSessionAnalyticsKey(session) {
  const lastMessage = Array.isArray(session?.messages)
    ? session.messages[session.messages.length - 1]
    : null;

  return [
    session?.id || "",
    session?.conversationId || session?.conversation_id || "",
    session?.updatedAt || session?.last_updated || "",
    Array.isArray(session?.messages) ? session.messages.length : 0,
    lastMessage?.id || "",
    lastMessage?.timestamp || "",
    lastMessage?.status || "",
  ].join("|");
}

export function buildWorkspaceAnalyticsKey({ documents = [], sessions = [] } = {}) {
  const safeDocuments = Array.isArray(documents) ? documents : [];
  const safeSessions = Array.isArray(sessions) ? sessions : [];

  return JSON.stringify({
    documents: safeDocuments.map(buildDocumentAnalyticsKey).sort(),
    sessions: safeSessions.map(buildSessionAnalyticsKey).sort(),
  });
}

export function buildAnalyticsSnapshotKey(snapshot) {
  const safeSnapshot = normalizeAnalyticsSnapshot(snapshot);

  return JSON.stringify({
    users: safeSnapshot.users.map((user) => [
      user?.id || "",
      user?.queries || 0,
      user?.documents || 0,
      user?.requests || 0,
      user?.lastActivity || "",
    ]),
    requests: safeSnapshot.requests.map((request) => [
      request?.id || "",
      request?.status || "",
      request?.updatedAt || request?.createdAt || "",
    ]),
    documents: safeSnapshot.documents.map(buildDocumentAnalyticsKey),
    queries: safeSnapshot.queries.map((query) => [
      query?.id || "",
      query?.content || "",
      query?.timestamp || "",
      query?.userKey || "",
    ]),
    topTopics: safeSnapshot.topTopics.map((topic) => [
      topic?.topic || "",
      topic?.value || 0,
    ]),
  });
}

export function buildAnalyticsSnapshot({ requests = [] } = {}) {
  const chatRecords = loadAllPersistedChatStates();
  const safeRequests = ensureArray(requests, []);
  const queries = chatRecords.flatMap(({ userKey, state }) =>
    state.sessions.flatMap((session) =>
      session.messages
        .filter((message) => message.role === "user")
        .map((message) => ({ ...message, userKey }))
    )
  );
  const documents = chatRecords.flatMap(({ state }) => getDocumentInventory(state));
  const users = buildUsers(chatRecords, safeRequests);
  const today = new Date().toDateString();
  const openRequests = safeRequests.filter((request) => request.status !== "closed").length;

  return {
    users,
    requests: safeRequests,
    documents,
    queries,
    metrics: [
      { label: "Total users", value: users.length || 1, tone: "blue" },
      { label: "Active users", value: users.filter((user) => user.lastActivity).length, tone: "teal" },
      {
        label: "Queries today",
        value: queries.filter((query) => new Date(query.timestamp || 0).toDateString() === today).length,
        tone: "purple",
      },
      { label: "Open requests", value: openRequests, tone: "slate" },
    ],
    queryTrend: groupByDay(queries, "timestamp"),
    documentUsage: documents
      .slice()
      .sort((left, right) => (right.references || 0) - (left.references || 0))
      .slice(0, 6)
      .map((document) => ({
        label: document.name.length > 18 ? `${document.name.slice(0, 18)}...` : document.name,
        value: document.references || 1,
      })),
    userActivity: users.slice(0, 6).map((user) => ({
      label: user.name,
      value: user.queries + user.requests,
    })),
    topQueries: queries.slice(-5).reverse(),
    topTopics: rankWords(queries),
  };
}

export function normalizeAnalyticsSnapshot(snapshot) {
  const safeSnapshot = ensureObject(snapshot, {});

  return {
    users: ensureArray(safeSnapshot.users, []),
    requests: ensureArray(safeSnapshot.requests, []),
    documents: ensureArray(safeSnapshot.documents, []),
    queries: ensureArray(safeSnapshot.queries, []),
    metrics: ensureArray(safeSnapshot.metrics, []),
    queryTrend: ensureArray(safeSnapshot.queryTrend, []),
    documentUsage: ensureArray(safeSnapshot.documentUsage, []),
    userActivity: ensureArray(safeSnapshot.userActivity, []),
    topQueries: ensureArray(safeSnapshot.topQueries, []),
    topTopics: ensureArray(safeSnapshot.topTopics, []),
    total_users: Number(safeSnapshot.total_users || 0),
    total_documents: Number(safeSnapshot.total_documents || 0),
    total_queries: Number(safeSnapshot.total_queries || 0),
  };
}

export async function getAdminAnalytics() {
  const response = await API.get("/analytics/admin");
  return getApiData(response, {
    endpoint: "/analytics/admin",
    defaultData: {},
  });
}

export async function getHrAnalytics() {
  const response = await API.get("/analytics/hr");
  return getApiData(response, {
    endpoint: "/analytics/hr",
    defaultData: {},
  });
}
