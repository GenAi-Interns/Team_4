import { Bot, Check, Copy, RotateCcw, UserRound } from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useState } from "react";

function formatTime(timestamp) {
  if (!timestamp) {
    return "";
  }

  return new Date(timestamp).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

function formatConfidence(value) {
  const normalized = Number(value);
  if (!Number.isFinite(normalized) || normalized <= 0) {
    return "";
  }
  return `${Math.round(Math.min(normalized, 1) * 100)}%`;
}

function MessageStatus({ status }) {
  if (status === "complete") {
    return (
      <span className="messageStatusIcon messageStatusComplete" title="Delivered">
        <Check size={11} />
      </span>
    );
  }

  if (status === "error") {
    return (
      <span className="messageStatusIcon messageStatusError" title="Error">
        <span>Error</span>
      </span>
    );
  }

  if (status === "streaming") {
    return (
      <span className="messageStatusIcon messageStatusStreaming" title="Generating...">
        <span>Live</span>
      </span>
    );
  }

  return null;
}

function MessageContent({ content, citations, activeSourceId, onSelectSource }) {
  const validCitations = useMemo(
    () =>
      citations.filter((citation) => {
        const sourceId = String(citation?.source_id || citation?.sourceId || "").trim();
        const signedUrl = String(citation?.signed_url || citation?.signedUrl || "").trim();
        const valid = Boolean(sourceId && signedUrl);

        if (!valid) {
          console.warn("INVALID_CITATION_REFERENCE", {
            source_id: sourceId,
            has_signed_url: Boolean(signedUrl),
          });
        }

        return valid;
      }),
    [citations]
  );
  const citationMap = useMemo(
    () =>
      new Map(
        validCitations.map((citation) => [`[${citation.citationIndex}]`, citation])
      ),
    [validCitations]
  );
  const segments = useMemo(
    () => String(content || "").split(/(\[\d+\])/g),
    [content]
  );

  return (
    <div className="messageContent">
      {segments.map((segment, index) => {
        const citation = citationMap.get(segment);

        if (!citation) {
          if (/^\[\d+\]$/.test(segment)) {
            console.warn("INVALID_CITATION_REFERENCE", {
              reference: segment,
            });
          }
          return <span key={`${segment}-${index}`}>{segment}</span>;
        }

        return (
          <button
            key={citation.id}
            type="button"
            className={`inlineCitation ${
              activeSourceId === citation.id ? "inlineCitationActive" : ""
            }`}
            onClick={() => {
              onSelectSource?.(citation);
            }}
          >
            {segment}
          </button>
        );
      })}
    </div>
  );
}

function ChatMessage({
  message,
  citations = [],
  activeSourceId = "",
  onRegenerate,
  onSelectSource,
}) {
  const safeMessage = message && typeof message === "object" ? message : {};
  const safeCitations = useMemo(
    () =>
      (Array.isArray(citations) ? citations : []).filter((citation) => {
        const sourceId = String(citation?.source_id || citation?.sourceId || "").trim();
        const signedUrl = String(citation?.signed_url || citation?.signedUrl || "").trim();
        return Boolean(sourceId && signedUrl);
      }),
    [citations]
  );
  const isUser = safeMessage.role === "user";
  const [copied, setCopied] = useState(false);
  const [visible, setVisible] = useState(false);
  const hasSources = !isUser && safeCitations.length > 0;

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => setVisible(true));
    return () => window.cancelAnimationFrame(frame);
  }, []);

  const handleCopy = useCallback(() => {
    navigator.clipboard?.writeText(safeMessage.content || "")
      .then(() => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      })
      .catch((error) => {
        console.error("[UI] Failed to copy assistant message", error);
      });
  }, [safeMessage.content]);

  return (
    <article
      className={`messageRow ${isUser ? "messageRowUser" : ""}`}
      style={{
        opacity: visible ? 1 : 0,
        transform: visible ? "translateY(0)" : "translateY(8px)",
        transition: "opacity 0.22s ease, transform 0.22s ease",
      }}
    >
      <div className="messageAvatar messageAvatarWorkspace">
        {isUser ? <UserRound size={15} /> : <Bot size={15} />}
      </div>

      <div className={`messageBubble ${isUser ? "messageBubbleUser" : "messageBubbleAssistant"}`}>
        <div className="messageHeader">
          <div className="messageHeaderMeta">
            <strong>{isUser ? "You" : "Assistant"}</strong>
            <span>
              {formatTime(safeMessage.timestamp)}
              {!isUser ? <MessageStatus status={safeMessage.status} /> : null}
            </span>
          </div>

          {!isUser ? (
            <div className="messageActions">
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={handleCopy}
                title={copied ? "Copied!" : "Copy response"}
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
              </button>

              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => onRegenerate?.()}
                disabled={!onRegenerate}
                title="Regenerate response"
              >
                <RotateCcw size={13} />
              </button>
            </div>
          ) : null}
        </div>

        <MessageContent
          content={
            safeMessage.content || (safeMessage.status === "streaming" ? "" : "Processing response...")
          }
          citations={safeCitations}
          activeSourceId={activeSourceId}
          onSelectSource={onSelectSource}
        />

        {hasSources ? (
          <div className="messageSourceStrip">
            {safeCitations.map((citation) => (
              <button
                key={citation.id}
                type="button"
                className={`messageSourceChip ${
                  activeSourceId === citation.id ? "messageSourceChipActive" : ""
                }`}
                onClick={() => {
                  onSelectSource?.(citation);
                }}
                title={citation.sourceLabel}
              >
                <span className="messageSourceChipIndex">
                  [{citation.citationIndex}]
                </span>
                <span className="messageSourceChipText">
                  {citation.documentName}
                  {citation.pageNumber ? ` (p. ${citation.pageNumber})` : ""}
                </span>
                {citation.matchedIntents?.length ? (
                  <span className="messageSourceChipMeta">
                    Matched: {citation.matchedIntents.join(", ")}
                    {formatConfidence(citation.confidence) ? ` - ${formatConfidence(citation.confidence)}` : ""}
                  </span>
                ) : null}
              </button>
            ))}
          </div>
        ) : null}
      </div>
    </article>
  );
}

export default memo(ChatMessage);
