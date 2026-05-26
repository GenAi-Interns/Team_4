import { Hash, Mail, Phone, ShieldUser, User } from "lucide-react";

function ProfileField({ icon: Icon, label, value }) {
  return (
    <div className="profileFieldV9">
      <div className="profileFieldV9Icon">
        <Icon size={15} />
      </div>
      <div className="profileFieldV9Copy">
        <div className="profileFieldV9Label">{label}</div>
        <div className="profileFieldV9Value">{value || "-"}</div>
      </div>
    </div>
  );
}

export default function ProfilePage({ user, documents, requests, sessions }) {
  const safeDocuments = Array.isArray(documents) ? documents : [];
  const safeRequests = Array.isArray(requests) ? requests : [];
  const safeSessions = Array.isArray(sessions) ? sessions : [];
  const queryCount = safeSessions.reduce(
    (count, session) =>
      count +
      (Array.isArray(session?.messages)
        ? session.messages.filter((message) => message?.role === "user").length
        : 0),
    0
  );
  const visibleDocumentCount =
    ["admin", "management", "hr"].includes((user?.role || "").toLowerCase())
      ? safeDocuments.length
      : safeDocuments.filter((document) => document?.origin === "upload").length;

  return (
    <div className="profilePageV9">
      <section className="profileCardV9">
        <div className="profileHeroV9">
          <div className="profileAvatar profileAvatarLarge">
            {(user?.name || user?.username || "D").charAt(0).toUpperCase()}
          </div>
          <div>
            <h1>{user?.name || user?.username}</h1>
            <p>{user?.email || "Employee profile"}</p>
          </div>
        </div>

        <div className="profileFieldsV9">
          <ProfileField icon={Hash} label="Employee ID" value={user?.employee_id} />
          <ProfileField icon={User} label="Full Name" value={user?.name || user?.username} />
          <ProfileField icon={Mail} label="Email" value={user?.email} />
          <ProfileField icon={Phone} label="Phone" value={user?.phone} />
          <ProfileField icon={ShieldUser} label="Role" value={user?.role} />
        </div>

        <div className="profileStatsV9">
          <div className="miniStat">
            <span>Queries</span>
            <strong>{queryCount}</strong>
          </div>
          <div className="miniStat">
            <span>Uploads</span>
            <strong>{visibleDocumentCount}</strong>
          </div>
          <div className="miniStat">
            <span>Requests</span>
            <strong>{safeRequests.length}</strong>
          </div>
        </div>
      </section>
    </div>
  );
}
