import { Activity, RefreshCw, ServerCog, ShieldCheck } from "lucide-react";
import GlassCard from "../cards/GlassCard";
import StatusBadge from "../ui/StatusBadge";

export default function AdminWorkbench({
  documents = [],
  onAction,
}) {
  const safeDocuments = Array.isArray(documents) ? documents : [];

  return (
    <div className="portalSectionStack">
      <div className="metricsGrid metricsGridCompact">
        <GlassCard eyebrow="Health" title="System status" description="Vector index and APIs">
          <div className="statusPanelList">
            <div className="statusPanelItem">
              <Activity size={18} />
              <div>
                <strong>Backend online</strong>
                <span>FastAPI and vector search available</span>
              </div>
              <StatusBadge status="embedded">Healthy</StatusBadge>
            </div>
            <div className="statusPanelItem">
              <ShieldCheck size={18} />
              <div>
                <strong>Supabase sync</strong>
                <span>Documents mirrored for policy retrieval</span>
              </div>
              <StatusBadge status="embedded">Synced</StatusBadge>
            </div>
          </div>
        </GlassCard>

        <GlassCard eyebrow="Operations" title="Index controls" description="Current backend behavior">
          <div className="actionStack">
            <button type="button" className="primaryActionButton" onClick={() => onAction?.("rebuild")}>
              <RefreshCw size={16} />
              Rebuild index
            </button>
            <button type="button" className="secondaryActionButton" onClick={() => onAction?.("health")}>
              <ServerCog size={16} />
              Run health check
            </button>
          </div>
          <p className="mutedCopy">
            Re-embedding is still performed by the existing backend workflow after uploads.
          </p>
        </GlassCard>
      </div>

      <GlassCard
        eyebrow="Library summary"
        title="Policy estate"
        description={`${safeDocuments.length} documents available to the assistant.`}
      >
        <div className="policyEstateRow">
          {safeDocuments.length ? (
            safeDocuments.slice(0, 5).map((document) => (
              <div key={document.id} className="policyEstatePill">
                <span>{document.name}</span>
                <StatusBadge status="embedded">Active</StatusBadge>
              </div>
            ))
          ) : (
            <p className="mutedCopy">No indexed documents are available yet.</p>
          )}
        </div>
      </GlassCard>
    </div>
  );
}
