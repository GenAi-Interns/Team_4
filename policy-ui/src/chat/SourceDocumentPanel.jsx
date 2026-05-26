import { Suspense, lazy, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, Minus, PanelRightClose, Plus } from "lucide-react";
import ErrorBoundary from "../app/ErrorBoundary";
import LoadingScreen from "../app/LoadingScreen";
import { logViewerEvent } from "./sourceUtils";

const PdfDocumentViewer = lazy(() => import("./PdfDocumentViewer"));

function getCitationMeta(citation) {
  const safeCitation = citation && typeof citation === "object" ? citation : {};
  const sourceId = String(safeCitation.source_id || safeCitation.sourceId || "").trim();
  const documentId = String(
    safeCitation.document_id ||
      safeCitation.documentId ||
      safeCitation.backendDocumentId ||
      ""
  ).trim();
  const citationId = String(
    safeCitation.id || safeCitation.citationId || sourceId || documentId || ""
  ).trim();
  const signedUrl = String(
    safeCitation.signed_url || safeCitation.signedUrl || safeCitation.sourceLink || ""
  ).trim();
  const page = safeCitation.pageNumber || safeCitation.page_number || 1;
  const viewerSelectionId = String(safeCitation.viewerSelectionId || "").trim();

  return {
    citationId,
    documentId,
    page,
    signedUrl,
    sourceId,
    viewerSelectionId,
  };
}

export default function SourceDocumentPanel({
  citation,
  open,
  onClose,
  workspaceReady = true,
  className = "",
}) {
  const safeCitation = useMemo(
    () => (citation && typeof citation === "object" ? citation : null),
    [citation]
  );
  const [pageNumber, setPageNumber] = useState(safeCitation?.pageNumber || 1);
  const [pageCount, setPageCount] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [viewerReloadToken, setViewerReloadToken] = useState("");
  const boundaryRecoveryRef = useRef(new Set());
  const resetFrameRef = useRef(0);
  const reloadSequenceRef = useRef(0);
  const citationMeta = useMemo(() => getCitationMeta(safeCitation), [safeCitation]);
  const citationIdentity = [
    citationMeta.viewerSelectionId,
    citationMeta.citationId,
    citationMeta.documentId,
    citationMeta.signedUrl,
  ].join(":");
  const lastCitationIdentityRef = useRef(citationIdentity);
  const citationChangedBeforeSync = lastCitationIdentityRef.current !== citationIdentity;
  const effectivePageNumber = citationChangedBeforeSync ? citationMeta.page || 1 : pageNumber;

  useEffect(() => {
    if (!safeCitation) {
      return;
    }

    reloadSequenceRef.current += 1;
    const nextReloadToken = `${Date.now()}-${reloadSequenceRef.current}`;

    setPageNumber(citationMeta.page || 1);
    setPageCount(0);
    setZoom(1);
    setViewerReloadToken(nextReloadToken);
    boundaryRecoveryRef.current.clear();
    lastCitationIdentityRef.current = citationIdentity;
    logViewerEvent("viewer_state_reset", {
      reason: "citation_changed",
      citation_id: citationMeta.citationId,
      source_id: citationMeta.sourceId,
      document_id: citationMeta.documentId,
      page: citationMeta.page,
      viewer_reload_token: nextReloadToken,
      viewer_selection_id: citationMeta.viewerSelectionId,
    });
  }, [
    citationMeta.citationId,
    citationMeta.documentId,
    citationMeta.page,
    citationMeta.signedUrl,
    citationMeta.sourceId,
    citationMeta.viewerSelectionId,
    citationIdentity,
    safeCitation,
  ]);

  useEffect(
    () => () => {
      window.cancelAnimationFrame(resetFrameRef.current);
    },
    []
  );

  if (!workspaceReady) {
    return (
      <aside className="sourcePanel">
        <LoadingScreen label="Loading source viewer..." />
      </aside>
    );
  }

  if (!open) {
    return null;
  }

  if (!safeCitation) {
    return (
      <aside className={`sourcePanel sourcePanelEmpty ${className}`.trim()}>
        <div className="sourcePanelHeader">
          <div>
            <span className="sourcePanelEyebrow">Document Viewer</span>
            <h3>Source preview</h3>
          </div>
          <button
            type="button"
            className="iconButton iconButtonSmall"
            onClick={() => onClose?.()}
            aria-label="Close source panel"
          >
            <PanelRightClose size={15} />
          </button>
        </div>

        <div className="sourcePanelEmptyState">
          <FileText size={18} />
          <strong>Select a citation</strong>
          <p>
            Click a source chip in the conversation to open the matching document
            preview here.
          </p>
        </div>
      </aside>
    );
  }

  return (
    <aside className={`sourcePanel ${className}`.trim()}>
      <div className="sourcePanelBody">
        <div className="sourcePanelViewerCard">
          <div className="sourcePanelViewerToolbar">
            <div className="sourcePanelViewerTitle">
              <strong>Preview</strong>
              <span>
                Page {effectivePageNumber}
                {pageCount ? ` of ${pageCount}` : ""}
              </span>
            </div>
            <div className="sourcePanelPager" aria-label="Document controls">
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => setPageNumber((current) => Math.max(1, current - 1))}
                disabled={effectivePageNumber <= 1}
                aria-label="Previous page"
              >
                <ChevronLeft size={14} />
              </button>
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() =>
                  setPageNumber((current) =>
                    pageCount ? Math.min(pageCount, current + 1) : current + 1
                  )
                }
                disabled={pageCount ? effectivePageNumber >= pageCount : false}
                aria-label="Next page"
              >
                <ChevronRight size={14} />
              </button>
              <span className="sourcePanelPagerDivider" />
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => setZoom((current) => Math.max(0.7, Number((current - 0.1).toFixed(2))))}
                disabled={zoom <= 0.7}
                aria-label="Zoom out"
              >
                <Minus size={14} />
              </button>
              <span className="sourcePanelZoomValue">{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => setZoom((current) => Math.min(1.6, Number((current + 0.1).toFixed(2))))}
                disabled={zoom >= 1.6}
                aria-label="Zoom in"
              >
                <Plus size={14} />
              </button>
              <span className="sourcePanelPagerDivider" />
              <button
                type="button"
                className="iconButton iconButtonSmall"
                onClick={() => onClose?.()}
                aria-label="Close source panel"
              >
                <PanelRightClose size={14} />
              </button>
            </div>
          </div>

          <ErrorBoundary
            name="Source document viewer"
            showRetry={false}
            resetKeys={[
              citationMeta.viewerSelectionId,
              citationMeta.citationId,
              citationMeta.sourceId,
              citationMeta.documentId,
              citationMeta.signedUrl,
              effectivePageNumber,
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
                citation_id: citationMeta.citationId,
                source_id: citationMeta.sourceId,
                document_id: citationMeta.documentId,
                page: effectivePageNumber,
                message: error?.message || "Source viewer failed",
              });

              const recoveryKey = [
                citationMeta.viewerSelectionId,
                citationMeta.citationId,
                citationMeta.documentId,
                effectivePageNumber,
                citationMeta.signedUrl,
              ].join(":");

              if (!boundaryRecoveryRef.current.has(recoveryKey)) {
                boundaryRecoveryRef.current.add(recoveryKey);
                window.cancelAnimationFrame(resetFrameRef.current);
                resetFrameRef.current = window.requestAnimationFrame(() => {
                  reloadSequenceRef.current += 1;
                  const nextReloadToken = `${Date.now()}-${reloadSequenceRef.current}`;

                  logViewerEvent("viewer_state_reset", {
                    reason: "error_boundary_auto_recovery",
                    citation_id: citationMeta.citationId,
                    source_id: citationMeta.sourceId,
                    document_id: citationMeta.documentId,
                    page: effectivePageNumber,
                    viewer_reload_token: nextReloadToken,
                  });
                  setViewerReloadToken(nextReloadToken);
                });
              }
            }}
            fallbackRender={() => (
              <div className="sourceViewerFallback">
                <strong>Document viewer is reloading</strong>
                <p>The selected citation is being refreshed automatically.</p>
              </div>
            )}
          >
            <Suspense fallback={<div className="sourceViewerLoading">Loading document viewer...</div>}>
              <PdfDocumentViewer
                key={`${citationMeta.documentId || citationMeta.sourceId || citationMeta.citationId || "document"}-${viewerReloadToken}`}
                citation={safeCitation}
                pageNumber={effectivePageNumber}
                reloadToken={viewerReloadToken}
                zoom={zoom}
                onPageCountChange={setPageCount}
                onPageNumberChange={setPageNumber}
              />
            </Suspense>
          </ErrorBoundary>
        </div>
      </div>
    </aside>
  );
}
