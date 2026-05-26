import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/esm/Page/AnnotationLayer.css";
import "react-pdf/dist/esm/Page/TextLayer.css";
import { buildPdfRequest, buildPdfUrl } from "../services/pdfAccess";
import { logViewerEvent } from "./sourceUtils";

pdfjs.GlobalWorkerOptions.workerSrc = `${process.env.PUBLIC_URL || ""}/pdf.worker.min.js`;
const SOURCE_VIEWER_LOAD_TIMEOUT_MS = 12000;

function resolveCitationPdfPath(citation) {
  if (!citation) {
    return "";
  }

  const directPath =
    citation.highlightedPdfPath ||
    citation.highlighted_pdf_path ||
    citation.signed_url ||
    citation.signedUrl ||
    citation.sourceLink ||
    citation.source_link ||
    citation.url ||
    citation.fileUrl ||
    citation.file_url ||
    "";

  if (directPath) {
    return String(directPath).replace(/\\/g, "/");
  }

  const documentId =
    citation.documentId ||
    citation.document_id ||
    citation.backendDocumentId ||
    citation.id ||
    "";

  return documentId ? `/documents/${documentId}/file` : "";
}

function clampPage(page, totalPages) {
  if (!totalPages) {
    return Math.max(1, page || 1);
  }

  return Math.min(Math.max(1, page || 1), totalPages);
}

function normalizeCitationMeta(citation) {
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

  return {
    citationId,
    documentId,
    sourceId,
  };
}

export default function PdfDocumentViewer({
  citation,
  pageNumber,
  reloadToken = "",
  zoom = 1,
  onPageCountChange,
  onPageNumberChange,
}) {
  const frameRef = useRef(null);
  const pageRefs = useRef(new Map());
  const observerRef = useRef(null);
  const reloadFrameRef = useRef(0);
  const reloadSequenceRef = useRef(0);
  const recoveryAttemptsRef = useRef(new Set());
  const observedPageRef = useRef(null);
  const previousReloadInputsRef = useRef("");
  const [pageWidth, setPageWidth] = useState(360);
  const [loadFailed, setLoadFailed] = useState(false);
  const [viewerSrc, setViewerSrc] = useState("");
  const [viewerKey, setViewerKey] = useState("");
  const [visiblePages, setVisiblePages] = useState(() => new Set([pageNumber || 1]));
  const [numPages, setNumPages] = useState(0);
  const safeCitation = citation && typeof citation === "object" ? citation : null;
  const { citationId, documentId, sourceId } = normalizeCitationMeta(safeCitation);
  const resolvedPdfPath = resolveCitationPdfPath(safeCitation);
  const pdfFile = useMemo(() => buildPdfRequest(viewerSrc), [viewerSrc]);
  const pdfUrl = useMemo(() => buildPdfUrl(viewerSrc), [viewerSrc]);
  const targetPage = Math.max(
    1,
    Number(pageNumber || safeCitation?.pageNumber || safeCitation?.page_number || 1) || 1
  );
  const citationPage = clampPage(
    safeCitation?.pageNumber || safeCitation?.page_number || pageNumber || 1,
    numPages || null
  );
  const normalizedHighlightBoxes = Array.isArray(safeCitation?.highlightBoxes)
    ? safeCitation.highlightBoxes.filter((box) =>
        [box?.left, box?.top, box?.width, box?.height].every((value) =>
          Number.isFinite(Number(value))
        )
      )
    : [];
  const pages = useMemo(
    () => (numPages ? [clampPage(targetPage, numPages)] : []),
    [numPages, targetPage]
  );

  const reloadViewer = useCallback(
    (reason = "citation_sync") => {
      if (!resolvedPdfPath) {
        setViewerSrc("");
        setViewerKey("");
        setLoadFailed(false);
        return;
      }

      reloadSequenceRef.current += 1;
      const nextReloadToken = `${Date.now()}-${reloadSequenceRef.current}`;
      const nextViewerKey = `${
        documentId || sourceId || citationId || "document"
      }-${targetPage}-${nextReloadToken}`;
      const payload = {
        reason,
        citation_id: citationId,
        source_id: sourceId,
        document_id: documentId,
        page: targetPage,
        viewer_key: nextViewerKey,
        reload_token: reloadToken,
      };

      logViewerEvent("viewer_reload_started", payload);
      logViewerEvent("viewer_state_reset", payload);
      setLoadFailed(false);
      setNumPages(0);
      setVisiblePages(new Set([targetPage]));
      pageRefs.current.clear();
      observerRef.current?.disconnect();
      setViewerKey(nextViewerKey);
      setViewerSrc((currentSrc) => {
        if (currentSrc) {
          logViewerEvent("iframe_src_changed", {
            ...payload,
            next_src: "",
          });
        }

        return "";
      });

      window.cancelAnimationFrame(reloadFrameRef.current);
      reloadFrameRef.current = window.requestAnimationFrame(() => {
        logViewerEvent("iframe_src_changed", {
          ...payload,
          next_src: buildPdfUrl(resolvedPdfPath),
        });
        setViewerSrc(resolvedPdfPath);
      });
    },
    [
      citationId,
      documentId,
      reloadToken,
      resolvedPdfPath,
      sourceId,
      targetPage,
    ]
  );

  const markLoadFailed = useCallback(
    (reason, error) => {
      logViewerEvent("viewer_paused", {
        reason,
        citation_id: citationId,
        source_id: sourceId,
        document_id: documentId,
        page: targetPage,
        viewer_key: viewerKey,
        message: error?.message || "",
      });
      setLoadFailed(true);
    },
    [citationId, documentId, sourceId, targetPage, viewerKey]
  );

  const notifyObservedPageChange = useCallback(
    (nextPage) => {
      if (!Number.isFinite(nextPage)) {
        return;
      }

      observedPageRef.current = nextPage;
      onPageNumberChange?.(nextPage);
    },
    [onPageNumberChange]
  );

  useEffect(() => {
    const nextReloadInputs = [
      citationId,
      documentId,
      sourceId,
      resolvedPdfPath,
      reloadToken,
    ].join(":");
    const pageWasObserved =
      observedPageRef.current !== null && observedPageRef.current === pageNumber;
    const onlyObservedPageChanged =
      previousReloadInputsRef.current === nextReloadInputs && pageWasObserved;

    previousReloadInputsRef.current = nextReloadInputs;
    observedPageRef.current = null;

    if (onlyObservedPageChanged) {
      return;
    }

    reloadViewer("citation_sync");
  }, [
    citationId,
    documentId,
    pageNumber,
    reloadToken,
    reloadViewer,
    resolvedPdfPath,
    sourceId,
  ]);

  useEffect(() => {
    if (!pdfUrl || numPages || loadFailed) {
      return undefined;
    }

    const timer = window.setTimeout(() => {
      markLoadFailed("load_timeout");
    }, SOURCE_VIEWER_LOAD_TIMEOUT_MS);

    return () => window.clearTimeout(timer);
  }, [loadFailed, markLoadFailed, numPages, pdfUrl]);

  useEffect(() => {
    if (!loadFailed || !resolvedPdfPath) {
      return undefined;
    }

    const recoveryKey = [
      citationId,
      documentId,
      sourceId,
      targetPage,
      resolvedPdfPath,
      reloadToken,
    ].join(":");

    if (recoveryAttemptsRef.current.has(recoveryKey)) {
      return undefined;
    }

    recoveryAttemptsRef.current.add(recoveryKey);
    const timer = window.setTimeout(() => {
      logViewerEvent("viewer_state_reset", {
        reason: "auto_recovery",
        citation_id: citationId,
        source_id: sourceId,
        document_id: documentId,
        page: targetPage,
        viewer_key: viewerKey,
      });
      reloadViewer("auto_recovery");
    }, 120);

    return () => window.clearTimeout(timer);
  }, [
    citationId,
    documentId,
    loadFailed,
    reloadToken,
    reloadViewer,
    resolvedPdfPath,
    sourceId,
    targetPage,
    viewerKey,
  ]);

  useEffect(
    () => () => {
      window.cancelAnimationFrame(reloadFrameRef.current);
    },
    []
  );

  useEffect(() => {
    if (!frameRef.current || typeof ResizeObserver === "undefined") {
      return undefined;
    }

    const observer = new ResizeObserver((entries) => {
      const nextEntry = entries?.[0];

      if (!nextEntry?.contentRect) {
        return;
      }

      const nextWidth = Math.max(320, Math.floor(nextEntry.contentRect.width - 20));
      setPageWidth(nextWidth);
    });

    observer.observe(frameRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const container = frameRef.current;

    if (!container || !numPages || typeof IntersectionObserver === "undefined") {
      return undefined;
    }

    observerRef.current?.disconnect();
    const nextObserver = new IntersectionObserver(
      (entries) => {
        const intersecting = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);

        if (intersecting[0]?.target?.dataset?.pageNumber) {
          notifyObservedPageChange(Number(intersecting[0].target.dataset.pageNumber));
        }

        setVisiblePages((current) => {
          const next = new Set(current);
          entries.forEach((entry) => {
            const observedPage = Number(entry.target.dataset.pageNumber);
            if (entry.isIntersecting && Number.isFinite(observedPage)) {
              next.add(observedPage);
              next.add(observedPage - 1);
              next.add(observedPage + 1);
            }
          });
          return next;
        });
      },
      {
        root: container,
        rootMargin: "420px 0px",
        threshold: [0.15, 0.35, 0.6],
      }
    );

    observerRef.current = nextObserver;
    pageRefs.current.forEach((element) => {
      if (element) {
        nextObserver.observe(element);
      }
    });

    return () => nextObserver.disconnect();
  }, [notifyObservedPageChange, numPages]);

  useEffect(() => {
    if (!numPages) {
      return;
    }

    const targetPage = clampPage(pageNumber, numPages);
    setVisiblePages((current) => {
      const next = new Set(current);
      next.add(targetPage - 1);
      next.add(targetPage);
      next.add(targetPage + 1);
      return next;
    });

    window.requestAnimationFrame(() => {
      pageRefs.current.get(targetPage)?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    });
  }, [numPages, pageNumber]);

  if (!resolvedPdfPath) {
    return (
      <div className="sourceViewerFallback">
        <strong>Document viewer could not load this file</strong>
        <p>The selected citation does not include a preview URL.</p>
      </div>
    );
  }

  if (!pdfUrl && !loadFailed) {
    return <div className="sourceViewerLoading">Loading document preview...</div>;
  }

  if (loadFailed) {
    return (
      <div className="sourceViewerFallback">
        <strong>Document viewer is reloading</strong>
        <p>The current citation is being retried automatically.</p>
      </div>
    );
  }

  return (
    <div className="sourceViewerFrame" ref={frameRef}>
      <Document
        key={viewerKey || `${documentId || sourceId || citationId || "document"}-${targetPage}-${reloadToken || "initial"}`}
        file={pdfFile || pdfUrl}
        loading={<div className="sourceViewerLoading">Loading document preview...</div>}
        onLoadError={(error) => markLoadFailed("load_error", error)}
        onLoadSuccess={({ numPages }) => {
          logViewerEvent("viewer_reload_completed", {
            citation_id: citationId,
            source_id: sourceId,
            document_id: documentId,
            page: targetPage,
            pages: numPages,
            viewer_key: viewerKey,
          });
          setLoadFailed(false);
          setNumPages(numPages);
          onPageCountChange?.(numPages);
          onPageNumberChange?.((current) => clampPage(current, numPages));
        }}
      >
        <div className="sourceViewerPages">
          {pages.map((page) => (
            <ViewerPage
              key={`${viewerKey || safeCitation?.id || pdfUrl}-${page}`}
              page={page}
              pageWidth={pageWidth}
              zoom={zoom}
              visiblePages={visiblePages}
              citationId={safeCitation?.id}
              citationPage={citationPage}
              highlightBoxes={normalizedHighlightBoxes}
              pageRefs={pageRefs}
            />
          ))}
        </div>
      </Document>
    </div>
  );
}

const ViewerPage = memo(function ViewerPage({
  page,
  pageWidth,
  zoom,
  visiblePages,
  citationId,
  citationPage,
  highlightBoxes,
  pageRefs,
}) {
  const shouldRender = visiblePages.has(page) || Math.abs(page - citationPage) <= 1;
  const isCitationPage = page === citationPage;
  const boxes =
    isCitationPage && highlightBoxes.length
      ? highlightBoxes
      : isCitationPage
        ? [{ left: 0.1, top: 0.22, width: 0.78, height: 0.11 }]
        : [];

  return (
    <section
      ref={(element) => {
        if (element) {
          pageRefs.current.set(page, element);
        } else {
          pageRefs.current.delete(page);
        }
      }}
      className={`sourceViewerPageShell ${isCitationPage ? "sourceViewerPageShellActive" : ""}`}
      data-page-number={page}
    >
      <div className="sourceViewerPageLabel">Page {page}</div>
      <div className="sourceViewerCanvas">
        {shouldRender ? (
          <Page
            pageNumber={page}
            width={pageWidth * zoom}
            renderAnnotationLayer={false}
            renderTextLayer={false}
            loading={<div className="sourceViewerPageSkeleton" />}
          />
        ) : (
          <div
            className="sourceViewerPageSkeleton"
            style={{ width: pageWidth * zoom, height: pageWidth * zoom * 1.32 }}
          />
        )}

        {boxes.map((box, index) => (
          <div
            key={`${citationId || "citation"}-${page}-${index}`}
            className="sourceViewerHighlight"
            style={{
              left: `${Number(box.left) * 100}%`,
              top: `${Number(box.top) * 100}%`,
              width: `${Number(box.width) * 100}%`,
              height: `${Number(box.height) * 100}%`,
            }}
          />
        ))}
      </div>
    </section>
  );
});
