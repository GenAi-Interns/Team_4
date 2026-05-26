import { useMemo, useState } from "react";
import { Send } from "lucide-react";

function statusBadgeStyle(status) {
  if (status === "closed") {
    return {
      background: "rgba(52,211,153,0.12)",
      color: "#34d399",
    };
  }

  if (status === "in_progress") {
    return {
      background: "rgba(96,165,250,0.12)",
      color: "#60a5fa",
    };
  }

  return {
    background: "rgba(251,191,36,0.12)",
    color: "#fbbf24",
  };
}

export default function HRContactPage({ requests = [], onSubmitRequest }) {
  const [form, setForm] = useState({
    subject: "",
    description: "",
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const safeRequests = useMemo(() => (Array.isArray(requests) ? requests : []), [requests]);

  const inputStyle = {
    padding: "10px 14px",
    borderRadius: 8,
    fontSize: 14,
    border: "1px solid rgba(255,255,255,0.08)",
    background: "rgba(255,255,255,0.04)",
    color: "#ececf1",
    outline: "none",
    fontFamily: "inherit",
  };

  async function handleSubmit() {
    if (!form.subject.trim() || !form.description.trim() || submitting) {
      return;
    }

    setSubmitting(true);
    setError("");

    try {
      await onSubmitRequest?.(form);
      setForm({ subject: "", description: "" });
    } catch (requestError) {
      setError(requestError?.message || "Unable to submit your request right now.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div style={{ maxWidth: 560, margin: "0 auto", padding: 24 }}>
      <h2 style={{ margin: "0 0 4px", fontSize: 20, fontWeight: 600, color: "#ececf1" }}>
        Contact HR
      </h2>
      <p style={{ margin: "0 0 24px", fontSize: 14, color: "#8e8ea0" }}>
        Submit a question or request to the HR team.
      </p>

      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 12,
          padding: 20,
          borderRadius: 12,
          background: "rgba(255,255,255,0.03)",
          border: "1px solid rgba(255,255,255,0.06)",
          marginBottom: 24,
        }}
      >
        <div>
          <label
            style={{
              display: "block",
              fontSize: 12,
              fontWeight: 500,
              color: "#8e8ea0",
              marginBottom: 6,
              textTransform: "uppercase",
              letterSpacing: "0.04em",
            }}
          >
            Subject
          </label>
          <input
            placeholder="What do you need help with?"
            value={form.subject}
            onChange={(event) =>
              setForm((current) => ({ ...current, subject: event.target.value }))
            }
            style={{ ...inputStyle, width: "100%" }}
            disabled={submitting}
          />
        </div>
        <div>
          <label
            style={{
              display: "block",
              fontSize: 12,
              fontWeight: 500,
              color: "#8e8ea0",
              marginBottom: 6,
              textTransform: "uppercase",
              letterSpacing: "0.04em",
            }}
          >
            Message
          </label>
          <textarea
            placeholder="Describe your request in detail..."
            value={form.description}
            onChange={(event) =>
              setForm((current) => ({ ...current, description: event.target.value }))
            }
            rows={4}
            style={{ ...inputStyle, width: "100%", resize: "vertical" }}
            disabled={submitting}
          />
        </div>

        {error ? (
          <div
            style={{
              color: "#f87171",
              fontSize: 13,
              padding: "10px 12px",
              borderRadius: 8,
              background: "rgba(248,113,113,0.08)",
              border: "1px solid rgba(248,113,113,0.18)",
            }}
          >
            {error}
          </div>
        ) : null}

        <button
          type="button"
          onClick={() => void handleSubmit()}
          disabled={!form.subject.trim() || !form.description.trim() || submitting}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 8,
            padding: "10px 16px",
            borderRadius: 8,
            border: "none",
            fontSize: 14,
            fontWeight: 600,
            background: "#ececf1",
            color: "#0f1117",
            cursor: submitting ? "not-allowed" : "pointer",
            alignSelf: "flex-start",
            opacity: submitting ? 0.6 : 1,
          }}
        >
          <Send size={14} />
          {submitting ? "Submitting..." : "Submit Request"}
        </button>
      </div>

      <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 600, color: "#ececf1" }}>
        Recent Requests
      </h3>
      {safeRequests.slice(0, 4).length ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {safeRequests.slice(0, 4).map((request) => {
            const badge = statusBadgeStyle(request.status);

            return (
              <div
                key={request.id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "12px 16px",
                  borderRadius: 10,
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid rgba(255,255,255,0.06)",
                  gap: 12,
                }}
              >
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1" }}>
                    {request.subject}
                  </div>
                  <div style={{ fontSize: 13, color: "#6b6b7b", marginTop: 2 }}>
                    {request.description}
                  </div>
                  {Array.isArray(request.replies) && request.replies.length ? (
                    <div style={{ fontSize: 11, color: "#60a5fa", marginTop: 4 }}>
                      {request.replies.length}{" "}
                      {request.replies.length === 1 ? "reply" : "replies"}
                    </div>
                  ) : null}
                </div>
                <span
                  style={{
                    padding: "4px 10px",
                    borderRadius: 999,
                    fontSize: 12,
                    fontWeight: 500,
                    background: badge.background,
                    color: badge.color,
                    flexShrink: 0,
                  }}
                >
                  {request.status.replace("_", " ")}
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <div
          style={{
            padding: "32px 20px",
            textAlign: "center",
            borderRadius: 12,
            border: "1px solid rgba(255,255,255,0.06)",
          }}
        >
          <div style={{ fontSize: 14, fontWeight: 500, color: "#ececf1", marginBottom: 4 }}>
            No requests yet
          </div>
          <div style={{ fontSize: 13, color: "#6b6b7b" }}>
            Submit your first HR request using the form above.
          </div>
        </div>
      )}
    </div>
  );
}
