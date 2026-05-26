import { API_BASE_URL } from "../services/api";
import { openPdfInNewTab } from "../services/pdfAccess";

function comparableName(value) {
  return String(value || "")
    .split(/[\\/]/)
    .pop()
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function safeNumber(value) {
  const normalized = Number(value);
  return Number.isFinite(normalized) && normalized > 0 ? normalized : null;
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

function normalizeMatchedIntents(value) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .map((item) => String(item || "").trim())
    .filter(Boolean);
}

function safeConfidence(value) {
  const normalized = Number(value);
  return Number.isFinite(normalized) && normalized > 0 ? normalized : null;
}

function getSourceObject(source) {
  return source && typeof source === "object" ? source : null;
}

const toast = {
  error(message) {
    if (typeof window === "undefined") {
      return;
    }

    window.dispatchEvent(
      new CustomEvent("policygpt:toast", {
        detail: {
          message,
          tone: "error",
        },
      })
    );
  },
};

export function logViewerEvent(event, payload = {}) {
  const eventName = String(event || "").trim();

  if (!eventName) {
    return;
  }

  const safePayload = payload && typeof payload === "object" ? payload : {};
  console.info(eventName, {
    ...safePayload,
    at: new Date().toISOString(),
  });
}

export function openSourceInNewTab(source) {
  const normalizedSource =
    source && typeof source === "object"
      ? {
          ...source,
          signed_url: source.signed_url || source.signedUrl || "",
          highlighted_pdf_path:
            source.highlighted_pdf_path || source.highlightedPdfPath || "",
        }
      : null;

  if (!normalizedSource?.signed_url) {
    console.warn("Missing signed URL");
    console.warn("SOURCE_OPEN_FAILED", {
      source_id: source?.source_id || source?.sourceId || "",
      document_id: source?.document_id || source?.documentId || "",
    });
    toast.error("Source unavailable");
    return false;
  }

  const openPath =
    normalizedSource.highlighted_pdf_path || normalizedSource.signed_url;

  openPdfInNewTab(openPath).catch((error) => {
    console.warn("SOURCE_OPEN_FAILED", {
      source_id: source?.source_id || source?.sourceId || "",
      document_id: source?.document_id || source?.documentId || "",
      message: error?.message || "Source open failed",
    });
    toast.error("Source unavailable");
  });
  return true;
}

export function buildPdfUrl(path) {
  const normalizedPath = String(path || "").trim();

  if (!normalizedPath) {
    return "";
  }

  if (
    normalizedPath.startsWith("http://") ||
    normalizedPath.startsWith("https://")
  ) {
    return normalizedPath;
  }

  return `${API_BASE_URL}${normalizedPath}`;
}

export function parseSourceLabel(value) {
  const sourceObject = getSourceObject(value);
  const objectLabel =
    sourceObject?.line ||
    sourceObject?.label ||
    sourceObject?.source ||
    sourceObject?.document_name ||
    sourceObject?.documentName ||
    sourceObject?.title ||
    sourceObject?.name ||
    "";
  const raw = String(sourceObject ? objectLabel : value || "").trim();
  const pageMatch =
    raw.match(/(?:^|[\s(-])(?:page|p\.)\s*(\d+)\)?$/i) ||
    raw.match(/-\s*page\s*(\d+)$/i) ||
    raw.match(/\(p\.\s*(\d+)\)$/i);
  const pageNumber = pageMatch ? safeNumber(pageMatch[1]) : null;
  const documentName = raw
    .replace(/\s*-\s*page\s*\d+\s*$/i, "")
    .replace(/\s*\(p\.\s*\d+\)\s*$/i, "")
    .replace(/\s+(?:page|p\.)\s*\d+\s*$/i, "")
    .trim();

  return {
    raw,
    sourceId: String(sourceObject?.source_id || sourceObject?.sourceId || "").trim(),
    pageNumber: pageNumber || safeNumber(sourceObject?.page || sourceObject?.page_number),
    documentName:
      documentName ||
      sourceObject?.document_name ||
      sourceObject?.documentName ||
      sourceObject?.title ||
      sourceObject?.name ||
      raw,
  };
}

function findDocumentMatch(parsedSource, documents, message) {
  const parsedSourceName = comparableName(parsedSource.documentName);
  const messageDocumentName = comparableName(message?.documentName);
  const messageDocumentId = String(message?.documentId || "").trim();
  const safeDocuments = Array.isArray(documents) ? documents : [];

  return (
    safeDocuments.find((document) => {
      if (messageDocumentId && String(document?.documentId || "").trim() === messageDocumentId) {
        return true;
      }

      const documentName = comparableName(document?.name);
      const storedName = comparableName(document?.storedFilename);

      return (
        (parsedSourceName && (documentName === parsedSourceName || storedName === parsedSourceName)) ||
        (messageDocumentName &&
          (documentName === messageDocumentName || storedName === messageDocumentName))
      );
    }) || null
  );
}

export function buildMessageSourceItems(message, documents = []) {
  if (!message || message.role === "user") {
    return [];
  }

  const rawSources =
    Array.isArray(message.sources) && message.sources.length
      ? message.sources
      : message.documentName
        ? [
            `${message.documentName}${
              message.pageNumber ? ` (p. ${message.pageNumber})` : ""
            }`,
          ]
        : [];

  const sourceItems = rawSources
    .map((source, index) => {
      const parsedSource = parseSourceLabel(source);
      const sourceObject = getSourceObject(source);
      const documentMatch = findDocumentMatch(parsedSource, documents, message);
      const primarySourceMatch =
        comparableName(parsedSource.documentName) === comparableName(message.documentName) ||
        (!message.documentName && index === 0) ||
        (index === 0 && !documentMatch);
      const documentName =
        parsedSource.documentName ||
        message.documentName ||
        documentMatch?.name ||
        "Document";
      const pageNumber =
        parsedSource.pageNumber ||
        safeNumber(sourceObject?.page || sourceObject?.page_number) ||
        (primarySourceMatch ? safeNumber(message.pageNumber) : null) ||
        safeNumber(documentMatch?.pageNumber);
      const documentId =
        sourceObject?.document_id ||
        sourceObject?.documentId ||
        (primarySourceMatch ? message.documentId : "") ||
        documentMatch?.documentId ||
        "";
      const chunkId = String(sourceObject?.chunk_id || sourceObject?.chunkId || "").trim();
      const sourceId = String(
        parsedSource.sourceId ||
          sourceObject?.source_id ||
          sourceObject?.sourceId ||
          (documentId && chunkId ? `${documentId}:${chunkId}` : "") ||
          (documentId && pageNumber ? `${documentId}:${pageNumber}` : "")
      ).trim();
      const signedUrl = String(
        sourceObject?.signed_url ||
          sourceObject?.signedUrl ||
          sourceObject?.source_link ||
          sourceObject?.sourceLink ||
          (primarySourceMatch ? message.sourceLink : "") ||
          ""
      ).trim();
      const highlightedPdfPath = primarySourceMatch
        ? sourceObject?.highlighted_pdf_path ||
          sourceObject?.highlightedPdfPath ||
          message.highlightedPdfPath ||
          signedUrl ||
          documentMatch?.sourceLink ||
          ""
        : sourceObject?.highlighted_pdf_path ||
          sourceObject?.highlightedPdfPath ||
          signedUrl ||
          documentMatch?.sourceLink ||
          "";
      const sourceLink = primarySourceMatch
        ? signedUrl ||
          sourceObject?.source_link ||
          sourceObject?.sourceLink ||
          sourceObject?.url ||
          sourceObject?.file_url ||
          sourceObject?.fileUrl ||
          message.sourceLink ||
          documentMatch?.sourceLink ||
          message.highlightedPdfPath ||
          ""
        : signedUrl ||
          sourceObject?.source_link ||
          sourceObject?.sourceLink ||
          sourceObject?.url ||
          sourceObject?.file_url ||
          sourceObject?.fileUrl ||
          documentMatch?.sourceLink ||
          "";
      const highlightBoxes = primarySourceMatch
        ? normalizeHighlightBoxes(
            sourceObject?.highlight_boxes ||
              sourceObject?.highlightBoxes ||
              message?.highlightBoxes
          )
        : [];

      return {
        id: `${message.id}-source-${index + 1}`,
        citationIndex: index + 1,
        label: `[${index + 1}] ${documentName}${pageNumber ? ` (p. ${pageNumber})` : ""}`,
        sourceLabel: parsedSource.raw || documentName,
        source_id: sourceId,
        sourceId,
        documentName,
        document_name: documentName,
        documentId,
        document_id: documentId,
        chunkId,
        chunk_id: chunkId,
        pageNumber,
        page_number: pageNumber,
        signedUrl,
        signed_url: signedUrl,
        highlightedPdfPath,
        highlighted_pdf_path: highlightedPdfPath,
        sourceLink,
        highlightBoxes,
        matchedIntents: normalizeMatchedIntents(sourceObject?.matched_intents || sourceObject?.matchedIntents),
        confidence: safeConfidence(sourceObject?.confidence || sourceObject?.intent_coverage_score || sourceObject?.intentCoverageScore),
        coverageSummary: String(sourceObject?.coverage_summary || sourceObject?.coverageSummary || "").trim(),
        pageReferences: Array.isArray(sourceObject?.page_references || sourceObject?.pageReferences)
          ? (sourceObject?.page_references || sourceObject?.pageReferences)
          : pageNumber
            ? [pageNumber]
            : [],
        fileSize: documentMatch?.fileSize || 0,
        hasPreview: Boolean(signedUrl || highlightedPdfPath || sourceLink),
      };
    })
    .filter((item) => {
      const valid = Boolean(item.source_id && item.signed_url);
      if (!valid) {
        console.warn("INVALID_CITATION_REFERENCE", {
          source_id: item.source_id || "",
          document_id: item.document_id || "",
          has_signed_url: Boolean(item.signed_url),
        });
      }
      return valid && (item.documentName || item.hasPreview);
    });

  const dedupedBySource = new Map();
  sourceItems.forEach((item) => {
    const key = item.sourceId
      ? `source:${String(item.sourceId).trim()}`
      : item.documentId && item.pageNumber
        ? `document:${String(item.documentId).trim()}:page:${item.pageNumber}`
        : item.documentId
          ? `document:${String(item.documentId).trim()}`
          : `name:${comparableName(item.documentName)}:page:${item.pageNumber || ""}`;
    const existing = dedupedBySource.get(key);
    if (!existing || (!existing.hasPreview && item.hasPreview)) {
      dedupedBySource.set(key, {
        ...existing,
        ...item,
        matchedIntents: item.matchedIntents?.length ? item.matchedIntents : existing?.matchedIntents || [],
        confidence: item.confidence || existing?.confidence || null,
        coverageSummary: item.coverageSummary || existing?.coverageSummary || "",
        pageReferences: item.pageReferences?.length ? item.pageReferences : existing?.pageReferences || [],
      });
    }
  });

  return Array.from(dedupedBySource.values()).map((item, index) => ({
    ...item,
    id: `${message.id}-source-${index + 1}`,
    citationIndex: index + 1,
    label: `[${index + 1}] ${item.documentName}${item.pageNumber ? ` (p. ${item.pageNumber})` : ""}`,
  }));
}
