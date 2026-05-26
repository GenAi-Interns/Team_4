import API, {
  ensureArray,
  ensureObject,
  ensureString,
  getApiArray,
  getApiData,
  getAuthHeaders,
} from "./api";
import { getPolicyErrorMessage } from "./policyService";

function normalizeStatus(value) {
  const normalized = ensureString(value, "").trim().toLowerCase();
  return ["open", "in_progress", "closed"].includes(normalized)
    ? normalized
    : "open";
}

function normalizePriority(value) {
  const normalized = ensureString(value, "").trim().toLowerCase();
  return ["low", "medium", "high"].includes(normalized)
    ? normalized
    : "medium";
}

function normalizeReply(reply) {
  const safeReply = ensureObject(reply, {});

  return {
    id: ensureString(safeReply.id, ""),
    requestId: ensureString(safeReply.requestId, safeReply.request_id || ""),
    userId: ensureString(safeReply.userId, safeReply.user_id || ""),
    userName: ensureString(safeReply.userName, safeReply.user_name || "User"),
    userRole: ensureString(safeReply.userRole, safeReply.user_role || "employee"),
    message: ensureString(safeReply.message, ""),
    createdAt: ensureString(safeReply.createdAt, safeReply.created_at || ""),
    eventType: ensureString(safeReply.eventType, safeReply.event_type || "reply"),
  };
}

export function normalizeHrRequest(request) {
  const safeRequest = ensureObject(request, {});

  return {
    id: ensureString(safeRequest.id, safeRequest.request_id || ""),
    requesterId: ensureString(safeRequest.requesterId, safeRequest.requester_id || ""),
    requesterUserId: ensureString(
      safeRequest.requesterUserId,
      safeRequest.requester_user_id || ""
    ),
    requesterName: ensureString(
      safeRequest.requesterName,
      safeRequest.requester_name || "Employee"
    ),
    requesterEmail: ensureString(
      safeRequest.requesterEmail,
      safeRequest.requester_email || ""
    ),
    subject: ensureString(safeRequest.subject, ""),
    description: ensureString(safeRequest.description, ""),
    priority: normalizePriority(safeRequest.priority),
    status: normalizeStatus(safeRequest.status),
    createdAt: ensureString(safeRequest.createdAt, safeRequest.created_at || ""),
    updatedAt: ensureString(
      safeRequest.updatedAt,
      safeRequest.updated_at || safeRequest.createdAt || safeRequest.created_at || ""
    ),
    replies: ensureArray(safeRequest.replies, []).map(normalizeReply),
  };
}

export async function fetchAllRequests(token) {
  const response = await API.get("/hr/requests", {
    headers: getAuthHeaders(token),
  });
  const requests = getApiArray(response, {
    endpoint: "/hr/requests",
    field: "requests",
  }).map(normalizeHrRequest);

  return requests;
}

export async function createHrRequest({ subject, description, priority }, token) {
  const response = await API.post(
    "/hr/requests",
    {
      subject: ensureString(subject, "").trim(),
      description: ensureString(description, "").trim(),
      priority: normalizePriority(priority),
    },
    {
      headers: getAuthHeaders(token),
    }
  );
  const payload = getApiData(response, {
    endpoint: "/hr/requests",
    defaultData: {},
  });
  return normalizeHrRequest(payload?.request || {});
}

export async function replyToHrRequest(requestId, message, token) {
  const response = await API.post(
    "/hr/reply",
    {
      request_id: ensureString(requestId, "").trim(),
      message: ensureString(message, "").trim(),
    },
    {
      headers: getAuthHeaders(token),
    }
  );
  const payload = getApiData(response, {
    endpoint: "/hr/reply",
    defaultData: {},
  });
  return normalizeReply(payload?.reply || {});
}

export async function updateHrRequestStatus(requestId, status, token) {
  const response = await API.post(
    "/hr/requests/status",
    {
      request_id: ensureString(requestId, "").trim(),
      status: normalizeStatus(status),
    },
    {
      headers: getAuthHeaders(token),
    }
  );
  const payload = getApiData(response, {
    endpoint: "/hr/requests/status",
    defaultData: {},
  });
  return normalizeHrRequest(payload?.request || {});
}

export async function updateHrRequest(requestId, updates, token) {
  if (updates?.status) {
    return updateHrRequestStatus(requestId, updates.status, token);
  }

  throw new Error("Unsupported HR request update.");
}

export function getHrRequestErrorMessage(error, fallback) {
  return getPolicyErrorMessage(error, fallback);
}
