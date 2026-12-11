import { useEffect, useState } from "react";
import Admin from "./Admin";
import Chat from "./Chat";
import Login from "./Login";
import { AuthError, getMe } from "./api";

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem("token"));
  const [isAdmin, setIsAdmin] = useState(false);
  const [view, setView] = useState("chat");

  function handleAuth(newToken) {
    localStorage.setItem("token", newToken);
    setToken(newToken);
  }

  function handleLogout() {
    localStorage.removeItem("token");
    setToken(null);
    setIsAdmin(false);
    setView("chat");
  }

  // After login, ask whether this user may see the admin page.
  useEffect(() => {
    if (!token) return;
    getMe(token)
      .then((me) => setIsAdmin(me.is_admin))
      .catch((err) => {
        if (err instanceof AuthError) handleLogout();
      });
  }, [token]);

  if (!token) return <Login onAuth={handleAuth} />;

  return (
    <>
      {/* Hidden rather than unmounted, so the conversation survives a visit to the admin page. */}
      <div hidden={view !== "chat"}>
        <Chat token={token} onLogout={handleLogout} onAdmin={isAdmin ? () => setView("admin") : null} />
      </div>
      {view === "admin" && <Admin token={token} onBack={() => setView("chat")} onLogout={handleLogout} />}
    </>
  );
}
