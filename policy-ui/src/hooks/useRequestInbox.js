import { useCallback, useEffect, useState } from "react";
import {
  createHrRequest,
  fetchAllRequests,
  getHrRequestErrorMessage,
  replyToHrRequest,
  updateHrRequestStatus,
} from "../services/hrService";

export default function useRequestInbox({ token, enabled = true } = {}) {
  const [requests, setRequests] = useState([]);
  const [loading, setLoading] = useState(Boolean(enabled && token));
  const [error, setError] = useState("");
  const [busyRequestIds, setBusyRequestIds] = useState({});

  const setBusy = useCallback((requestId, action) => {
    const normalizedRequestId = String(requestId || "").trim();

    if (!normalizedRequestId) {
      return;
    }

    setBusyRequestIds((current) => ({
      ...current,
      [normalizedRequestId]: action,
    }));
  }, []);

  const clearBusy = useCallback((requestId) => {
    const normalizedRequestId = String(requestId || "").trim();

    if (!normalizedRequestId) {
      return;
    }

    setBusyRequestIds((current) => {
      const nextState = { ...current };
      delete nextState[normalizedRequestId];
      return nextState;
    });
  }, []);

  const refresh = useCallback(
    async ({ silent = false } = {}) => {
      if (!enabled || !token) {
        setRequests([]);
        setLoading(false);
        setError("");
        return [];
      }

      if (!silent) {
        setLoading(true);
      }

      setError("");

      try {
        const nextRequests = await fetchAllRequests(token);
        setRequests(nextRequests);
        return nextRequests;
      } catch (requestError) {
        const message = getHrRequestErrorMessage(
          requestError,
          "Unable to load HR requests right now."
        );
        setError(message);
        throw requestError;
      } finally {
        setLoading(false);
      }
    },
    [enabled, token]
  );

  useEffect(() => {
    if (!enabled || !token) {
      setRequests([]);
      setLoading(false);
      setError("");
      return;
    }

    void refresh();
  }, [enabled, refresh, token]);

  const submitRequest = useCallback(
    async (payload) => {
      if (!token) {
        throw new Error("Auth required");
      }

      setError("");

      try {
        const createdRequest = await createHrRequest(payload, token);
        await refresh({ silent: true });
        return createdRequest;
      } catch (requestError) {
        const message = getHrRequestErrorMessage(
          requestError,
          "Unable to submit the HR request right now."
        );
        setError(message);
        throw new Error(message);
      }
    },
    [refresh, token]
  );

  const sendReply = useCallback(
    async (requestId, message) => {
      if (!token) {
        throw new Error("Auth required");
      }

      setBusy(requestId, "reply");
      setError("");

      try {
        const reply = await replyToHrRequest(requestId, message, token);
        await refresh({ silent: true });
        return reply;
      } catch (requestError) {
        const replyMessage = getHrRequestErrorMessage(
          requestError,
          "Unable to send the reply right now."
        );
        setError(replyMessage);
        throw new Error(replyMessage);
      } finally {
        clearBusy(requestId);
      }
    },
    [clearBusy, refresh, setBusy, token]
  );

  const setRequestStatus = useCallback(
    async (requestId, status) => {
      if (!token) {
        throw new Error("Auth required");
      }

      setBusy(requestId, "status");
      setError("");

      try {
        const request = await updateHrRequestStatus(requestId, status, token);
        await refresh({ silent: true });
        return request;
      } catch (requestError) {
        const statusMessage = getHrRequestErrorMessage(
          requestError,
          "Unable to update the request status right now."
        );
        setError(statusMessage);
        throw new Error(statusMessage);
      } finally {
        clearBusy(requestId);
      }
    },
    [clearBusy, refresh, setBusy, token]
  );

  return {
    requests,
    loading,
    error,
    busyRequestIds,
    refresh,
    submitRequest,
    sendReply,
    setRequestStatus,
  };
}
