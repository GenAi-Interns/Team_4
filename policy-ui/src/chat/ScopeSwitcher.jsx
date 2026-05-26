import { Building2, Layers3, UserRound } from "lucide-react";

const SCOPE_OPTIONS = [
  {
    key: "personal",
    label: "Personal",
    icon: UserRound,
    description: "Private conversations and uploaded documents",
  },
  {
    key: "company",
    label: "Company",
    icon: Building2,
    description: "Shared company knowledge and policies",
  },
  {
    key: "hybrid",
    label: "Hybrid",
    icon: Layers3,
    description: "Personal and company knowledge together",
  },
];

export default function ScopeSwitcher({
  value = "company",
  onChange,
  counts = {},
  compact = false,
}) {
  return (
    <div className={`scopeSwitcher ${compact ? "scopeSwitcherCompact" : ""}`}>
      <div className="scopeSwitcherTrack" role="tablist" aria-label="Assistant scope">
        {SCOPE_OPTIONS.map(({ key, label, icon: Icon, description }) => {
          const active = value === key;
          const count = Number(counts?.[key] || 0);

          return (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={active}
              className={`scopeSwitcherOption ${active ? "scopeSwitcherOptionActive" : ""}`}
              onClick={() => onChange?.(key)}
              title={description}
            >
              <span className="scopeSwitcherOptionIcon">
                <Icon size={compact ? 14 : 15} />
              </span>
              <span className="scopeSwitcherOptionLabel">{label}</span>
              <span className="scopeSwitcherOptionCount">{count}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
