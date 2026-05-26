import API, { AUTH_STORAGE_KEY, getApiData } from "./api";
import { normalizeRole } from "../utils/roles";

export const STORAGE_KEY = AUTH_STORAGE_KEY;

export function normalizeAuthUser(data) {
  if (!data) {
    return null;
  }

  const resolvedRole = data.portal_role || data.role || "employee";

  return {
    id: data.id || data.user_id || data.employee_id || data.username || "",
    employee_id: data.employee_id || "",
    name: data.name || "",
    username: data.username || "",
    email: data.email || "",
    phone: data.phone || "",
    role: normalizeRole(resolvedRole) || "employee",
    portal_role: normalizeRole(resolvedRole) || "employee",
    token: data.token || "",
  };
}

export async function loginUser(credentials) {
  const response = await API.post("/auth/login", credentials, {
    timeout: 15000,
  });
  return normalizeAuthUser(
    getApiData(response, {
      endpoint: "/auth/login",
      defaultData: {},
    })
  );
}

export async function registerUser(payload) {
  const response = await API.post("/auth/register", payload, {
    timeout: 15000,
  });
  return normalizeAuthUser(
    getApiData(response, {
      endpoint: "/auth/register",
      defaultData: {},
    })
  );
}

export async function getCurrentUser() {
  const response = await API.get("/auth/me");
  return normalizeAuthUser(
    getApiData(response, {
      endpoint: "/auth/me",
      defaultData: {},
    })
  );
}

export function clearStoredUser() {
  localStorage.removeItem(STORAGE_KEY);
}
