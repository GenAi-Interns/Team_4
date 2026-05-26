export default function ToastViewport({ toasts = [] }) {
  const safeToasts = Array.isArray(toasts) ? toasts.filter(Boolean) : [];

  return (
    <div className="toastViewport">
      {safeToasts.map((toast) => (
        <div
          key={toast.id}
          className={`toastCard ${toast.tone === "error" ? "toastCardError" : "toastCardSuccess"}`}
        >
          {toast.message}
        </div>
      ))}
    </div>
  );
}
