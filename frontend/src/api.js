const BASE = "/api";

export async function login(email, password) {
  const res = await fetch(`${BASE}/auth/login`, {
    method: "POST",
    body: new URLSearchParams({ username: email, password }),
  });
  if (!res.ok) throw new Error("Incorrect email or password.");
  return (await res.json()).access_token;
}

export async function register(email, password) {
  const res = await fetch(`${BASE}/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? "Registration failed.");
  }
  return (await res.json()).access_token;
}

// previousQuestions: the user's earlier questions in this conversation, oldest first.
// The server rewrites a follow-up to stand alone and reports it in a "query" event.
// When the agent acts instead of answering, a "steps" event lists its tool calls.
export async function streamChat(token, question, previousQuestions, { onQuery, onSteps, onCitations, onToken }) {
  const res = await fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify({ question, previous_questions: previousQuestions }),
  });
  if (res.status === 429 || res.status === 503) {
    // Our limits explain themselves in detail; Cloud Run's own 503 is not JSON.
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? "Server error.");
  }
  if (!res.ok) throw new Error(res.status === 401 ? "Your session has expired. Please log in again." : "Server error.");

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += value;
    const parts = buffer.split("\n\n");
    // The last part may be half an event; keep it until the rest arrives.
    buffer = parts.pop();

    for (const part of parts) {
      if (!part.startsWith("data: ")) continue;
      const event = JSON.parse(part.slice(6));
      if (event.type === "query") onQuery?.(event.question);
      if (event.type === "steps") onSteps?.(event.items);
      if (event.type === "citations") onCitations(event.items);
      if (event.type === "token") onToken(event.text);
      // The server failed mid-answer; Chat.jsx shows this message as an error bubble.
      if (event.type === "error") throw new Error(event.message);
    }
  }
}

// Thrown when the server answers 401, so the caller can log the user out.
export class AuthError extends Error {}

async function authorized(token, path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: { ...options.headers, Authorization: `Bearer ${token}` },
  });
  if (res.status === 401) throw new AuthError("Your session has expired. Please log in again.");
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? "Server error.");
  }
  return res.json();
}

// { email, is_admin } for the signed-in user.
export function getMe(token) {
  return authorized(token, "/me");
}

// kind: "handoffs" or "tickets". Open items, newest first.
export function listOpen(token, kind) {
  return authorized(token, `/admin/${kind}?status=open`);
}

export function closeItem(token, kind, id) {
  return authorized(token, `/admin/${kind}/${id}/close`, { method: "POST" });
}

// Open hand-offs whose agent run is paused until a person replies (AGENT_ENGINE=langgraph).
export function listWaitingHandoffs(token) {
  return authorized(token, "/admin/handoffs/waiting");
}

// Resumes the paused run with the reply and closes the hand-off.
export function replyToHandoff(token, id, text) {
  return authorized(token, `/admin/handoffs/${id}/reply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
}

// The signed-in user's hand-offs that a person has replied to, newest reply first.
export function listHandoffReplies(token) {
  return authorized(token, "/handoffs/replies");
}
