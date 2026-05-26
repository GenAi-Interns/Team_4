import ErrorBoundary from "../../app/ErrorBoundary";
import SourceDocumentPanel from "../../chat/SourceDocumentPanel";

export default function DocumentViewer({
  activeDocument,
  open,
  onClose,
  workspaceReady = true,
  mobile = false,
}) {
  if (!open) {
    return null;
  }

  const viewerResetKeys = [
    activeDocument?.viewerSelectionId || "",
    activeDocument?.source_id || activeDocument?.sourceId || activeDocument?.id || "",
    activeDocument?.document_id || activeDocument?.documentId || "",
    activeDocument?.signed_url || activeDocument?.signedUrl || "",
    activeDocument?.pageNumber || activeDocument?.page_number || "",
    open,
  ];

  return (
    <div className={`documentViewerV9 ${mobile ? "documentViewerV9Mobile" : ""}`}>
      <ErrorBoundary
        name="Source document panel"
        showRetry={false}
        resetKeys={viewerResetKeys}
        onError={(error) => {
          console.warn("SOURCE_OPEN_FAILED", {
            source_id: activeDocument?.source_id || activeDocument?.sourceId || "",
            document_id: activeDocument?.document_id || activeDocument?.documentId || "",
            message: error?.message || "Source panel failed",
          });
        }}
        fallbackRender={() => (
          <aside className={`sourcePanel sourcePanelEmpty ${mobile ? "documentViewerV9PanelMobile" : "documentViewerV9Panel"}`}>
            <div className="sourcePanelEmptyState">
              <strong>Source unavailable</strong>
              <p>The selected source could not be rendered safely.</p>
            </div>
          </aside>
        )}
      >
        <SourceDocumentPanel
          citation={activeDocument}
          open={open}
          onClose={onClose}
          workspaceReady={workspaceReady}
          className={mobile ? "documentViewerV9PanelMobile" : "documentViewerV9Panel"}
        />
      </ErrorBoundary>
    </div>
  );
}
