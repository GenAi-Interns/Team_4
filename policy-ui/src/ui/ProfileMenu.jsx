import { useEffect, useRef, useState } from "react";
import { ChevronDown, LogOut } from "lucide-react";
import { useLocation } from "react-router-dom";

export default function ProfileMenu({
  user,
  subtitle,
  items = [],
  onLogout,
}) {
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);

  useEffect(() => {
    function handleClickOutside(event) {
      if (!rootRef.current?.contains(event.target)) {
        setOpen(false);
      }
    }

    function handleEscape(event) {
      if (event.key === "Escape") {
        setOpen(false);
      }
    }

    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", handleEscape);

    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleEscape);
    };
  }, []);

  useEffect(() => {
    setOpen(false);
  }, [location.hash, location.pathname, location.search]);

  return (
    <div className="profileMenu" ref={rootRef}>
      <button
        type="button"
        className={`profileMenuTrigger ${open ? "profileMenuTriggerOpen" : ""}`}
        onClick={() => setOpen((current) => !current)}
        aria-expanded={open}
      >
        <div className="profileAvatar profileAvatarSmall">
          {(user?.name || user?.username || "D").charAt(0).toUpperCase()}
        </div>
        <div className="profileMenuIdentity">
          <strong>{user?.name || user?.username || "DockTalk user"}</strong>
          <span>{subtitle}</span>
        </div>
        <ChevronDown size={16} />
      </button>

      {open ? (
        <div className="profileMenuPanel">
          {items.map((item) => (
            <button
              key={item.label}
              type="button"
              className="profileMenuItem"
              onClick={() => {
                item.onClick?.();
                setOpen(false);
              }}
            >
              <span>{item.label}</span>
            </button>
          ))}

          <button
            type="button"
            className="profileMenuItem profileMenuItemDanger"
            onClick={() => {
              onLogout?.();
              setOpen(false);
            }}
          >
            <LogOut size={15} />
            <span>Logout</span>
          </button>
        </div>
      ) : null}
    </div>
  );
}
