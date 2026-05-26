import { memo, useCallback, useEffect, useRef, useState } from "react";
import LoadingScreen from "../app/LoadingScreen";
import TopBar from "../components/rag/TopBar";
import ChatWindow from "../components/rag/ChatWindow";
import DocumentViewer from "../components/rag/DocumentViewer";
import { logViewerEvent } from "../chat/sourceUtils";
import { logComponentEvent } from "../services/api";

function EmployeeChat({
  session,
  messages,
  busy,
  workflowState,
  onSend,
  searchValue,
  onOpenUpload,
  onOpenVoice,
  onRetryWorkspace,
  canUpload = false,
  quickActions = [],
  onInputFocus,
  onInputBlur,
  serviceMode = "company",
  onChangeServiceMode,
  role = "employee",
  onSelectDocument,
  documents = [],
  workspaceReady = true,
}) {
  const [isNarrowViewport, setIsNarrowViewport] = useState(
    () => typeof window !== "undefined" && window.innerWidth < 1180
  );
  const [viewerDoc, setViewerDoc] = useState(null);
  const viewerSelectionRef = useRef(0);

  useEffect(() => {
    logComponentEvent("chat workspace mounted", {
      role,
      serviceMode,
      sessionId: session?.id || "",
    });

    return () => {
      logComponentEvent("chat workspace unmounted", {
        role,
        serviceMode,
        sessionId: session?.id || "",
      });
    };
  }, [role, serviceMode, session?.id]);

  useEffect(() => {
    const handleResize = () => {
      setIsNarrowViewport(window.innerWidth < 1180);
    };

    handleResize();
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    setViewerDoc(null);
  }, [serviceMode, session?.id]);

  const handleSelectDocument = useCallback(
    (document) => {
      if (!document) {
        return;
      }

      viewerSelectionRef.current += 1;
      const selectedAt = Date.now();
      const documentId = String(document?.documentId || document?.document_id || "").trim();
      const sourceId = String(document?.source_id || document?.sourceId || "").trim();
      const citationId = String(document?.id || document?.citationId || sourceId || "").trim();
      const pageNumber = document?.pageNumber || document?.page_number || 1;
      const viewerSelectionId = `${
        citationId || documentId || "citation"
      }-${pageNumber}-${selectedAt}-${viewerSelectionRef.current}`;

      logViewerEvent("citation_selected", {
        citation_id: citationId,
        source_id: sourceId,
        document_id: documentId,
        page: pageNumber,
        viewer_selection_id: viewerSelectionId,
      });
      logViewerEvent("viewer_state_reset", {
        reason: "citation_selected",
        citation_id: citationId,
        source_id: sourceId,
        document_id: documentId,
        page: pageNumber,
        viewer_selection_id: viewerSelectionId,
      });

      setViewerDoc({
        ...document,
        viewerSelectedAt: selectedAt,
        viewerSelectionId,
      });
      onSelectDocument?.(documentId);
    },
    [onSelectDocument]
  );

  const handleCloseViewer = useCallback(() => {
    setViewerDoc(null);
    onSelectDocument?.("");
  }, [onSelectDocument]);

  if (!workspaceReady) {
    return <LoadingScreen label="Loading workspace..." />;
  }

  return (
    <div className="assistantChatV9">
      <TopBar serviceMode={serviceMode} onChangeServiceMode={onChangeServiceMode} />

      <div className="assistantChatV9Body">
        <div className="assistantChatV9Pane">
          <ChatWindow
            session={session}
            messages={messages}
            busy={busy}
            workflowState={workflowState}
            onSend={onSend}
            searchValue={searchValue}
            onSelectDocument={handleSelectDocument}
            activeDocument={viewerDoc}
            onOpenUpload={onOpenUpload}
            onOpenVoice={onOpenVoice}
            canUpload={canUpload}
            quickActions={quickActions}
            onInputFocus={onInputFocus}
            onInputBlur={onInputBlur}
            serviceMode={serviceMode}
            role={role}
            documents={documents}
            onRetryWorkspace={onRetryWorkspace}
          />
        </div>

        {!isNarrowViewport && viewerDoc ? (
          <DocumentViewer
            activeDocument={viewerDoc}
            open={Boolean(viewerDoc)}
            onClose={handleCloseViewer}
            workspaceReady={workspaceReady}
          />
        ) : null}
      </div>

      {isNarrowViewport && viewerDoc ? (
        <div className="assistantChatV9Overlay" role="presentation">
          <button
            type="button"
            className="assistantChatV9OverlayBackdrop"
            aria-label="Close document viewer"
            onClick={handleCloseViewer}
          />
          <div className="assistantChatV9OverlaySheet">
            <DocumentViewer
              activeDocument={viewerDoc}
              open={Boolean(viewerDoc)}
              onClose={handleCloseViewer}
              workspaceReady={workspaceReady}
              mobile
            />
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default memo(EmployeeChat);
