let currentSessionId = generateSessionId();

const alphaSlider = document.getElementById("alpha-slider");
const alphaValueEl = document.getElementById("alpha-value");
const alphaModeEl = document.getElementById("alpha-mode");
const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const documentsList = document.getElementById("documents-list");
const sessionsList = document.getElementById("sessions-list");
const chatMessages = document.getElementById("chat-messages");
const askForm = document.getElementById("ask-form");
const queryInput = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const sessionTitleEl = document.getElementById("session-title");
const sessionIdBadge = document.getElementById("session-id-badge");

function generateSessionId() {
  return "session-" + Math.random().toString(36).substring(2, 10);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function updateAlphaLabel() {
  const val = parseFloat(alphaSlider.value);
  alphaValueEl.textContent = val.toFixed(2);
  if (val === 0) {
    alphaModeEl.textContent = "Pure BM25 Keyword";
  } else if (val === 1) {
    alphaModeEl.textContent = "Pure FAISS Semantic";
  } else if (val < 0.4) {
    alphaModeEl.textContent = "Keyword-Heavy Hybrid";
  } else if (val > 0.6) {
    alphaModeEl.textContent = "Semantic-Heavy Hybrid";
  } else {
    alphaModeEl.textContent = "Balanced Hybrid";
  }
}

function setSessionHeader(title) {
  sessionTitleEl.textContent = title || "New Chat";
  sessionIdBadge.textContent = currentSessionId;
}

function renderMessagePair(query, answer, alpha, sources = []) {
  const welcome = chatMessages.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.textContent = query;
  chatMessages.appendChild(userDiv);

  const assistantDiv = document.createElement("div");
  assistantDiv.className = "msg assistant";

  let sourcesHtml = "";
  if (sources && sources.length > 0) {
    const items = sources
      .map(
        (s, idx) => `
        <div class="source-item">
          <div class="source-scores">
            <strong>[Source ${idx + 1}] ${escapeHtml(s.filename)}</strong> (Chunk ${s.chunk_index}) —
            Hybrid: <strong>${s.hybrid_score}</strong> |
            BM25: ${s.bm25_score} |
            Vector: ${s.vector_score}
          </div>
          <div>${escapeHtml(s.content)}</div>
        </div>`
      )
      .join("");

    sourcesHtml = `
      <details class="sources-box">
        <summary>View ${sources.length} Retrieved Source(s)</summary>
        ${items}
      </details>`;
  }

  assistantDiv.innerHTML = `
    <div class="msg-answer">${escapeHtml(answer)}</div>
    <div class="msg-meta">α = ${Number(alpha).toFixed(2)}</div>
    ${sourcesHtml}
  `;
  chatMessages.appendChild(assistantDiv);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function loadDocuments() {
  try {
    const res = await fetch("/api/documents");
    const data = await res.json();
    const docs = data.documents || [];
    if (docs.length === 0) {
      documentsList.innerHTML = `<li class="empty-state">No files indexed yet.</li>`;
      return;
    }
    documentsList.innerHTML = docs
      .map(
        (d) => `
        <li>
          <strong>${escapeHtml(d.filename)}</strong>
          <span class="item-meta">${d.file_type.toUpperCase()} · ${d.chunk_count} chunks</span>
        </li>`
      )
      .join("");
  } catch (err) {
    console.error("Failed to load documents:", err);
  }
}

async function loadSessions() {
  try {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    const sessions = data.sessions || [];
    if (sessions.length === 0) {
      sessionsList.innerHTML = `<li class="empty-state">No past sessions.</li>`;
      return;
    }
    sessionsList.innerHTML = sessions
      .map(
        (s) => `
        <li class="clickable ${s.id === currentSessionId ? "active" : ""}" data-id="${escapeHtml(s.id)}" data-title="${escapeHtml(s.title)}">
          <strong>${escapeHtml(s.title || "Untitled")}</strong>
          <span class="item-meta">${escapeHtml(s.id)}</span>
        </li>`
      )
      .join("");

    sessionsList.querySelectorAll("li.clickable").forEach((li) => {
      li.addEventListener("click", () => loadSessionHistory(li.dataset.id, li.dataset.title));
    });
  } catch (err) {
    console.error("Failed to load sessions:", err);
  }
}

async function loadSessionHistory(sessionId, title) {
  currentSessionId = sessionId;
  setSessionHeader(title || "Chat History");
  chatMessages.innerHTML = "";
  try {
    const res = await fetch(`/api/history/${encodeURIComponent(sessionId)}`);
    const data = await res.json();
    const messages = data.messages || [];
    if (messages.length === 0) {
      chatMessages.innerHTML = `<div class="welcome-card"><p>No messages in this session.</p></div>`;
    } else {
      messages.forEach((m) =>
        renderMessagePair(m.query_text, m.answer_text, m.alpha_weight, m.retrieved_sources)
      );
    }
    loadSessions();
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  uploadBtn.disabled = true;
  uploadStatus.className = "status-text";
  uploadStatus.textContent = "Indexing document...";

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    uploadStatus.className = "status-text ok";
    uploadStatus.textContent = `Indexed ${data.document.chunk_count} chunks.`;
    fileInput.value = "";
    loadDocuments();
  } catch (err) {
    uploadStatus.className = "status-text err";
    uploadStatus.textContent = err.message;
  } finally {
    uploadBtn.disabled = false;
  }
});

askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;

  const alpha = parseFloat(alphaSlider.value);
  queryInput.value = "";
  sendBtn.disabled = true;

  const welcome = chatMessages.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const tempLoader = document.createElement("div");
  tempLoader.className = "msg assistant";
  tempLoader.textContent = "Retrieving & generating answer...";
  chatMessages.appendChild(tempLoader);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        session_id: currentSessionId,
        alpha,
        top_k: 5,
      }),
    });
    const data = await res.json();
    tempLoader.remove();

    if (!res.ok) throw new Error(data.detail || "Request failed");

    setSessionHeader(query.slice(0, 50));
    renderMessagePair(data.query, data.answer, data.alpha, data.sources);
    loadSessions();
  } catch (err) {
    tempLoader.textContent = `Error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
  }
});

newChatBtn.addEventListener("click", () => {
  currentSessionId = generateSessionId();
  setSessionHeader("New Chat");
  chatMessages.innerHTML = `
    <div class="welcome-card">
      <h3>New Chat Session</h3>
      <p>Adjust α and ask a question about your indexed documents.</p>
    </div>`;
  loadSessions();
});

alphaSlider.addEventListener("input", updateAlphaLabel);

// Initial load
updateAlphaLabel();
setSessionHeader("New Chat");
loadDocuments();
loadSessions();