export default function LoadingScreen({ label = "Loading workspace..." }) {
  return (
    <div className="panelLoader" role="status" aria-live="polite">
      {label}
    </div>
  );
}
