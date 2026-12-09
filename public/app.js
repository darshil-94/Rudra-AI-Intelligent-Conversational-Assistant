const form = document.getElementById("chat-form");
const input = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const messagesList = document.getElementById("messages-list");
const emptyState = document.getElementById("empty-state");
const newThreadBtn = document.getElementById("new-thread-btn");
const threadLabel = document.getElementById("thread-label");

let threadId = `thread-${Date.now()}`;
threadLabel.textContent = `Thread: ${threadId}`;

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function linkifyCitations(text, citations) {
  const escaped = escapeHtml(text);
  if (!citations || citations.length === 0) return escaped;

  const urlMap = new Map(citations.map((c) => [String(c.index), c.url]));
  return escaped.replace(/\[(\d+)\]/g, (match, num) => {
    const url = urlMap.get(num);
    if (!url) return match;
    return `<a class="citation-badge" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">[${num}]</a>`;
  });
}

function appendUserMessage(text) {
  emptyState.style.display = "none";
  const card = document.createElement("div");
  card.className = "message-card user";
  card.innerHTML = `
    <div class="message-role">You</div>
    <div class="answer-body">${escapeHtml(text)}</div>
  `;
  messagesList.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
}

function appendAssistantLoading() {
  const card = document.createElement("div");
  card.className = "message-card assistant";
  card.innerHTML = `
    <div class="message-role">Rudra AI</div>
    <div class="answer-body">Searching the web &amp; synthesizing citations...</div>
  `;
  messagesList.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
  return card;
}

function renderAssistantMessage(card, data) {
  let sourcesHtml = "";
  if (data.citations && data.citations.length > 0) {
    const items = data.citations
      .map(
        (c) => `
        <a class="source-card" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer">
          <div><span class="source-index">[${c.index}]</span>${escapeHtml(c.title)}</div>
          <span class="source-url">${escapeHtml(c.url)}</span>
        </a>`
      )
      .join("");
    sourcesHtml = `<div class="sources-grid">${items}</div>`;
  }

  card.innerHTML = `
    <div class="message-role">Rudra AI</div>
    ${sourcesHtml}
    <div class="answer-body">${linkifyCitations(data.answer, data.citations)}</div>
  `;
  card.scrollIntoView({ behavior: "smooth", block: "end" });
}

async function sendQuery(queryText) {
  const message = queryText.trim();
  if (!message) return;

  appendUserMessage(message);
  input.value = "";
  sendBtn.disabled = true;

  const loadingCard = appendAssistantLoading();
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId, message }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Request failed");
    }
    renderAssistantMessage(loadingCard, data);
  } catch (err) {
    loadingCard.innerHTML = `
      <div class="message-role">Rudra AI</div>
      <div class="answer-body">Error: ${escapeHtml(err.message)}</div>
    `;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuery(input.value);
});

newThreadBtn.addEventListener("click", () => {
  threadId = `thread-${Date.now()}`;
  threadLabel.textContent = `Thread: ${threadId}`;
  messagesList.innerHTML = "";
  emptyState.style.display = "block";
  input.focus();
});

document.querySelectorAll(".suggestion-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendQuery(chip.textContent));
});
