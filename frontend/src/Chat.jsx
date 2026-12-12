import { useEffect, useRef, useState } from "react";
import { streamChat } from "./api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Earlier questions sent with each question, so the server can resolve "it" or "that".
const PREVIOUS_QUESTIONS = 3;

// Pieces of one long section share a label; list each section once, at its best rank.
// The server sends citations sorted by distance, so the first one seen is the closest.
function uniqueSources(citations) {
  const seen = new Set();
  return citations.filter((citation) => {
    const key = `${citation.title} ${citation.article_no}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

// What each agent tool did, shown as one muted line per step above the reply.
const STEP_LABELS = {
  search_federal_register: "Searched the Federal Register",
  create_ticket: "Created a ticket",
  handoff_to_human: "Handed off to a person",
  answer_regulation_question: "Answered from the knowledge base",
};

function stepLine(step) {
  const label = STEP_LABELS[step.tool] ?? step.tool;
  return step.outcome === "ok" ? label : `${label} (failed: ${step.outcome})`;
}

// onAdmin: opens the admin page; null for users who are not admins.
export default function Chat({ token, onLogout, onAdmin }) {
  const [messages, setMessages] = useState([]);
  const [citations, setCitations] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function send(event) {
    event.preventDefault();
    const question = input.trim();
    if (!question || busy) return;

    const previousQuestions = messages
      .filter((message) => message.role === "user")
      .map((message) => message.text)
      .slice(-PREVIOUS_QUESTIONS);

    setInput("");
    setBusy(true);
    setCitations([]);
    setMessages((prev) => [...prev, { role: "user", text: question }, { role: "assistant", text: "" }]);

    try {
      await streamChat(token, question, previousQuestions, {
        onQuery: (query) => updateLast((last) => ({ ...last, query })),
        onSteps: (steps) => updateLast((last) => ({ ...last, steps })),
        onCitations: setCitations,
        onToken: (text) => updateLast((last) => ({ ...last, text: last.text + text })),
      });
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", text: err.message }]);
    } finally {
      setBusy(false);
    }
  }

  // Replace the last message (the assistant answer being streamed).
  function updateLast(change) {
    setMessages((prev) => {
      const next = [...prev];
      next[next.length - 1] = change(next[next.length - 1]);
      return next;
    });
  }

  // The previous questions are read from the messages, so clearing these clears them too.
  function newConversation() {
    setMessages([]);
    setCitations([]);
    setInput("");
  }

  const sources = uniqueSources(citations);

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">US Labor Law Assistant</span>
        <div className="topbar-actions">
          {onAdmin && <button className="link" onClick={onAdmin}>Admin</button>}
          <button className="link" onClick={newConversation} disabled={busy}>New conversation</button>
          <button className="link" onClick={onLogout}>Log out</button>
        </div>
      </header>

      <main className="layout">
        <section className="conversation">
          <div className="messages">
            {messages.length === 0 && <p className="empty">Try asking: "Do I get paid for sleeping time during a 24-hour shift?"</p>}

            {messages.map((message, index) => (
              <div key={index} className={`bubble ${message.role}`}>
                {message.role === "assistant" ? (
                  <>
                    {message.query && <p className="muted searched-for">Searched for: {message.query}</p>}
                    {message.steps?.map((step, i) => (
                      <p key={i} className="muted agent-step">{stepLine(step)}</p>
                    ))}
                    {message.text ? (
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.text}</ReactMarkdown>
                    ) : (
                      <span className="typing">···</span>
                    )}
                  </>
                ) : (
                  message.text
                )}
              </div>
            ))}


            <div ref={bottomRef} />
          </div>

          <form className="composer" onSubmit={send}>
            <input
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask a question…"
              disabled={busy}
            />
            <button type="submit" disabled={busy || !input.trim()}>Send</button>
          </form>
        </section>

        <aside className="sources">
          <h2>Sources</h2>
          {sources.length === 0 && <p className="muted">Regulations used for the answer will appear here.</p>}

          {sources.map((citation) => (
            <a
              key={`${citation.title} ${citation.article_no}`}
              className="source-card"
              href={citation.source_url}
              target="_blank"
              rel="noreferrer"
            >
              <span className="source-title">{citation.title}</span>
              <span className="source-article">{citation.article_no}</span>
              {citation.chapter && <span className="source-chapter">{citation.chapter}</span>}
              <span className="source-score">distance {citation.distance.toFixed(3)}</span>
            </a>
          ))}
        </aside>
      </main>
    </div>
  );
}
