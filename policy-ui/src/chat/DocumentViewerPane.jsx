import { ExternalLink, FileText, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import ErrorBoundary from "../app/ErrorBoundary";
import PdfDocumentViewer from "./PdfDocumentViewer";
import { buildPdfUrl, logViewerEvent, openSourceInNewTab } from "./sourceUtils";

export default function DocumentViewerPane({ citation, onClose, stacked = false }) {
  const safeCitation = useMemo(
    () => (citation && typeof citation === "object" ? citation : null),
    [citation]
  );
  const [pageNumber, setPageNumber] = useState(safeCitation?.pageNumber || 1);
  const [pageCount, setPageCount] = useState(0);
  const [viewerReloadToken, setViewerReloadToken] = useState("");
  const reloadSequenceRef = useRef(0);
  const recoveryRef = useRef(new Set());
  const resetFrameRef = useRef(0);
  const citationId = String(
    safeCitation?.id ||
      safeCitation?.citationId ||
      safeCitation?.source_id ||
      safeCitation?.sourceId ||
      ""
  ).trim();
  const sourceId = String(safeCitation?.source_id || safeCitation?.sourceId || "").trim();
  const documentId = String(safeCitation?.document_id || safeCitation?.documentId || "").trim();
  const viewerSelectionId = String(safeCitation?.viewerSelectionId || "").trim();
  const sourceUrl = buildPdfUrl(
    safeCitation?.highlightedPdfPath ||
      safeCitation?.highlighted_pdf_path ||
      safeCitation?.signed_url ||
      safeCitation?.signedUrl ||
      safeCitation?.sourceLink ||
      ""
  );

  useEffect(() => {
    if (!safeCitation) {
      return;
    }

    reloadSequenceRef.current += 1;
    const nextReloadToken = `${Date.now()}-${reloadSequenceRef.current}`;

    setPageNumber(safeCitation?.pageNumber || safeCitation?.page_number || 1);
    setPageCount(0);
    setViewerReloadToken(nextReloadToken);
    recoveryRef.current.clear();
    logViewerEvent("viewer_state_reset", {
      reason: "citation_changed",
      citation_id: citationId,
      source_id: sourceId,
      document_id: documentId,
      page: safeCitation?.pageNumber || safeCitation?.page_number || 1,
      viewer_reload_token: nextReloadToken,
      viewer_selection_id: viewerSelectionId,
    });
  }, [
    citationId,
    documentId,
    safeCitation,
    safeCitation?.pageNumber,
    safeCitation?.page_number,
    sourceId,
    viewerSelectionId,
  ]);

  useEffect(
    () => () => {
      window.cancelAnimationFrame(resetFrameRef.current);
    },
    []
  );

  if (!safeCitation) {
    return null;
  }

  return (
    <aside
      style={{
        width: stacked ? "100%" : 420,
        maxWidth: stacked ? "100%" : "40vw",
        borderLeft: stacked ? "none" : "1px solid rgba(255,255,255,0.06)",
        borderTop: stacked ? "1px solid rgba(255,255,255,0.06)" : "none",
        background: "#1a1a2e",
        display: "flex",
        flexDirection: "column",
        height: stacked ? "50vh" : "100%",
        overflow: "hidden",
        flexShrink: 0,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "flex-start",
          justifyContent: "space-between",
          gap: 12,
          padding: "12px 14px",
          borderBottom: "1px solid rgba(255,255,255,0.06)",
          flexShrink: 0,
        }}
      >
        <div style={{ minWidth: 0, flex: 1 }}>
          <div
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
              fontSize: 11,
              fontWeight: 600,
              textTransform: "uppercase",
              letterSpacing: "0.08em",
              color: "#8e8ea0",
              marginBottom: 8,
            }}
          >
            <FileText size={13} />
            Source Preview
          </div>
          <div
            style={{
              fontSize: 15,
              fontWeight: 600,
              color: "#ececf1",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
            title={safeCitation.documentName}
          >
            {safeCitation.documentName || "Source document"}
          </div>
          <div style={{ marginTop: 4, fontSize: 12, color: "#8e8ea0" }}>
            {safeCitation.pageNumber ? `Page ${safeCitation.pageNumber}` : "Preview ready"}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
          {sourceUrl ? (
            <a
              href={sourceUrl}
              target="_blank"
              rel="noreferrer"
              style={{
                width: 30,
                height: 30,
                borderRadius: 8,
                display: "grid",
                placeItems: "center",
                color: "#8e8ea0",
                background: "transparent",
              }}
              title="Open source file"
              onClick={(event) => {
                event.preventDefault();
                openSourceInNewTab(safeCitation);
              }}
            >
              <ExternalLink size={14} />
            </a>
          ) : null}
          <button
            type="button"
            onClick={() => onClose?.()}
            style={{
              width: 30,
              height: 30,
              borderRadius: 8,
              border: "none",
              background: "transparent",
              color: "#8e8ea0",
              display: "grid",
              placeItems: "center",
              cursor: "pointer",
            }}
            aria-label="Close source panel"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div style={{ padding: 12, flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            padding: "0 2px 10px",
            color: "#8e8ea0",
            fontSize: 12,
            flexShrink: 0,
          }}
        >
          <span>
            {safeCitation.label || safeCitation.sourceLabel || "Citation preview"}
          </span>
          <span>
            Page {pageNumber}
            {pageCount ? ` of ${pageCount}` : ""}
          </span>
        </div>

        <div style={{ flex: 1, minHeight: 0 }}>
          <ErrorBoundary
            name="Source document viewer"
            showRetry={false}
            resetKeys={[
              viewerSelectionId,
              citationId,
              sourceId,
              documentId,
              safeCitation?.signed_url || safeCitation?.signedUrl || "",
              pageNumber,
              viewerReloadToken,
            ]}
            onError={(error) => {
              console.warn("SOURCE_OPEN_FAILED", {
                source_id: safeCitation?.source_id || safeCitation?.sourceId || "",
                document_id: safeCitation?.document_id || safeCitation?.documentId || "",
                message: error?.message || "Source viewer failed",
              });
              logViewerEvent("viewer_paused", {
                reason: "error_boundary",
                citation_id: citationId,
                source_id: sourceId,
                document_id: documentId,
                page: pageNumber,
                message: error?.message || "Source viewer failed",
              });

              const recoveryKey = [
                viewerSelectionId,
                citationId,
                documentId,
                pageNumber,
                safeCitation?.signed_url || safeCitation?.signedUrl || "",
              ].join(":");

              if (!recoveryRef.current.has(recoveryKey)) {
                recoveryRef.current.add(recoveryKey);
                window.cancelAnimationFrame(resetFrameRef.current);
                resetFrameRef.current = window.requestAnimationFrame(() => {
                  reloadSequenceRef.current += 1;
                  const nextReloadToken = `${Date.now()}-${reloadSequenceRef.current}`;

                  logViewerEvent("viewer_state_reset", {
                    reason: "error_boundary_auto_recovery",
                    citation_id: citationId,
                    source_id: sourceId,
                    document_id: documentId,
                    page: pageNumber,
                    viewer_reload_token: nextReloadToken,
                  });
                  setViewerReloadToken(nextReloadToken);
                });
              }
            }}
            fallbackRender={() => (
              <div className="sourceViewerFallback">
                <strong>Preview unavailable</strong>
                <p>The source can still be opened in a separate tab if needed.</p>
                <button
                  type="button"
                  className="sourceViewerFallbackLink"
                  onClick={() => openSourceInNewTab(safeCitation)}
                >
                  Open source file
                </button>
              </div>
            )}
          >
            <PdfDocumentViewer
              citation={safeCitation}
              pageNumber={pageNumber}
              reloadToken={viewerReloadToken}
              onPageCountChange={setPageCount}
              onPageNumberChange={setPageNumber}
            />
          </ErrorBoundary>
        </div>
      </div>
    </aside>
  );
}
