export default function AdminSettingsPage({ snapshot }) {
  const safeSnapshot =
    snapshot && typeof snapshot === "object"
      ? snapshot
      : { users: [], documents: [] };
  const users = Array.isArray(safeSnapshot.users) ? safeSnapshot.users : [];
  const documents = Array.isArray(safeSnapshot.documents) ? safeSnapshot.documents : [];

  return (
    <div className="pageStack pageStackNarrow">
      <section className="glassPanel">
        <div className="sectionHeading">
          <div>
            <h3>System status</h3>
            <p>Frontend-only overview with the backend workflow left unchanged.</p>
          </div>
        </div>

        <div className="listPanel">
          <div className="requestRow">
            <div>
              <strong>Analytics source</strong>
              <p>Workspace activity, persisted chat sessions, and backend-synced HR request records.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Healthy</span>
            </div>
          </div>
          <div className="requestRow">
            <div>
              <strong>Tracked users</strong>
              <p>{users.length} active profiles in this browser workspace.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Live</span>
            </div>
          </div>
          <div className="requestRow">
            <div>
              <strong>Tracked documents</strong>
              <p>{documents.length} indexed references surfaced in the UI.</p>
            </div>
            <div className="requestMeta">
              <span className="pill">Synced</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
