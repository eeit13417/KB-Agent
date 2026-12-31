import { useEffect, useState } from "react";
import { AuthError, closeItem, listOpen, listWaitingHandoffs, replyToHandoff } from "./api";

function formatTime(iso) {
  return new Date(iso).toLocaleString();
}

const TABLES = [
  {
    kind: "handoffs",
    title: "Pending hand-offs",
    empty: "No pending hand-offs.",
    columns: [
      ["Reason", (item) => item.reason],
      ["Last message", (item) => item.last_message],
    ],
  },
  {
    kind: "tickets",
    title: "Open tickets",
    empty: "No open tickets.",
    columns: [
      ["Category", (item) => item.category],
      ["Summary", (item) => item.summary],
    ],
  },
];

export default function Admin({ token, onBack, onLogout }) {
  const [items, setItems] = useState({ handoffs: null, tickets: null });
  const [error, setError] = useState("");
  // Ids of hand-offs paused until a person replies, and the reply being written for each.
  const [waiting, setWaiting] = useState(new Set());
  const [drafts, setDrafts] = useState({});

  // A 401 on any admin call logs the user out, as the chat does.
  function handleError(err) {
    if (err instanceof AuthError) onLogout();
    else setError(err.message);
  }

  useEffect(() => {
    for (const { kind } of TABLES) {
      listOpen(token, kind)
        .then((list) => setItems((prev) => ({ ...prev, [kind]: list })))
        .catch(handleError);
    }
    listWaitingHandoffs(token)
      .then((list) => setWaiting(new Set(list.map((item) => item.id))))
      .catch(handleError);
  }, [token]);

  async function close(kind, id) {
    try {
      await closeItem(token, kind, id);
      setItems((prev) => ({ ...prev, [kind]: prev[kind].filter((item) => item.id !== id) }));
    } catch (err) {
      handleError(err);
    }
  }

  // The reply resumes the paused run and closes the hand-off, so it leaves the pending list.
  async function reply(id) {
    const text = (drafts[id] ?? "").trim();
    if (!text) return;
    try {
      await replyToHandoff(token, id, text);
      setItems((prev) => ({ ...prev, handoffs: prev.handoffs.filter((item) => item.id !== id) }));
      setWaiting((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
      setDrafts((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
    } catch (err) {
      handleError(err);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">US Labor Law Assistant · Admin</span>
        <div className="topbar-actions">
          <button className="link" onClick={onBack}>Back to chat</button>
          <button className="link" onClick={onLogout}>Log out</button>
        </div>
      </header>

      <main className="admin">
        {error && <p className="error">{error}</p>}

        {TABLES.map(({ kind, title, empty, columns }) => (
          <section key={kind} className="admin-section">
            <h2>{title}</h2>
            {items[kind] === null && <p className="muted">Loading…</p>}
            {items[kind]?.length === 0 && <p className="muted">{empty}</p>}
            {items[kind]?.length > 0 && (
              <table className="admin-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>User</th>
                    {columns.map(([label]) => <th key={label}>{label}</th>)}
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {items[kind].map((item) => (
                    <tr key={item.id}>
                      <td className="nowrap">{formatTime(item.created_at)}</td>
                      <td>{item.user_email}</td>
                      {columns.map(([label, value]) => <td key={label}>{value(item)}</td>)}
                      <td>
                        <div className="row-actions">
                          {kind === "handoffs" && waiting.has(item.id) && (
                            <div className="reply-box">
                              <textarea
                                rows={3}
                                maxLength={2000}
                                placeholder="Reply in the user's chat…"
                                value={drafts[item.id] ?? ""}
                                onChange={(event) =>
                                  setDrafts((prev) => ({ ...prev, [item.id]: event.target.value }))
                                }
                              />
                              <button onClick={() => reply(item.id)} disabled={!(drafts[item.id] ?? "").trim()}>
                                Reply
                              </button>
                            </div>
                          )}
                          <button className="secondary" onClick={() => close(kind, item.id)}>Close</button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
        ))}
      </main>
    </div>
  );
}
