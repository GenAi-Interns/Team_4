export default function TopBar({ serviceMode, onChangeServiceMode }) {
  const modes = [
    { key: "personal", label: "Personal" },
    { key: "company", label: "Company" },
    { key: "hybrid", label: "Hybrid" },
  ];

  return (
    <div className="topBarV9">
      <div className="topBarV9Track">
        {modes.map(({ key, label }) => {
          const isActive = serviceMode === key;

          return (
            <button
              key={key}
              type="button"
              onClick={() => onChangeServiceMode?.(key)}
              className={`topBarV9Button ${isActive ? "topBarV9ButtonActive" : ""}`}
            >
              {label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
