const widget = document.getElementById("rudra-widget");
const launcher = document.getElementById("widget-launcher");
const closeWidgetBtn = document.getElementById("close-widget-btn");
const backdropOpenBtn = document.getElementById("backdrop-open-btn");

const form = document.getElementById("chat-form");
const input = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const messagesList = document.getElementById("messages-list");
const emptyState = document.getElementById("empty-state");
const newThreadBtn = document.getElementById("new-thread-btn");
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");

let threadId = createThreadId();

function createThreadId() {
  return `thread-${Date.now()}`;
}

function setWidgetOpen(isOpen) {
  widget.classList.toggle("is-open", isOpen);
  launcher.classList.toggle("is-hidden", isOpen);
  launcher.setAttribute("aria-expanded", String(isOpen));
  if (isOpen) {
    input.focus();
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatInlineMarkdown(escapedLine, citations) {
  let out = escapedLine
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  if (citations && citations.length > 0) {
    const urlMap = new Map(citations.map((c) => [String(c.index), c.url]));
    out = out.replace(/\[(\d+)\]/g, (match, num) => {
      const url = urlMap.get(num);
      if (!url) return match;
      return `<a class="citation-badge" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">[${num}]</a>`;
    });
  }
  return out;
}

function formatAnswer(text, citations) {
  const lines = escapeHtml(text).split(/\r?\n/);
  const blocks = [];
  let listItems = [];

  const flushList = () => {
    if (listItems.length > 0) {
      blocks.push(`<ul>${listItems.join("")}</ul>`);
      listItems = [];
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushList();
      continue;
    }
    const bulletMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (bulletMatch) {
      listItems.push(`<li>${formatInlineMarkdown(bulletMatch[1], citations)}</li>`);
    } else {
      flushList();
      blocks.push(`<p>${formatInlineMarkdown(trimmed, citations)}</p>`);
    }
  }
  flushList();

  return blocks.join("") || `<p>${formatInlineMarkdown(escapeHtml(text), citations)}</p>`;
}

function appendUserMessage(text) {
  emptyState.style.display = "none";
  const card = document.createElement("div");
  card.className = "msg user";
  card.innerHTML = `
    <div class="msg-meta"><span class="msg-role">You</span></div>
    <div class="answer-body">${escapeHtml(text)}</div>
  `;
  messagesList.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
}

function appendAssistantLoading() {
  const card = document.createElement("div");
  card.className = "msg assistant";
  card.innerHTML = `
    <div class="msg-meta"><span class="msg-role">Rudra</span></div>
    <div class="typing-row">
      <span class="typing-dots" aria-hidden="true">
        <span></span><span></span><span></span>
      </span>
      <span>Searching &amp; synthesizing...</span>
    </div>
  `;
  messagesList.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "end" });
  return card;
}

function renderAssistantMessage(card, data) {
  let searchBadge = "";
  if (data.used_web_search && data.search_queries && data.search_queries.length > 0) {
    const queryText = data.search_queries.join(" · ");
    searchBadge = `<span class="search-pill" title="${escapeHtml(queryText)}">Searched: ${escapeHtml(queryText)}</span>`;
  }

  let sourcesHtml = "";
  if (data.citations && data.citations.length > 0) {
    const pills = data.citations
      .map(
        (c) => `
        <a class="source-pill" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(c.title)}">
          <span class="source-index">[${c.index}]</span>
          <span class="source-title">${escapeHtml(c.title)}</span>
        </a>`
      )
      .join("");
    sourcesHtml = `<div class="sources-row">${pills}</div>`;
  }

  card.innerHTML = `
    <div class="msg-meta">
      <span class="msg-role">Rudra</span>
      ${searchBadge}
    </div>
    ${sourcesHtml}
    <div class="answer-body">${formatAnswer(data.answer, data.citations)}</div>
  `;

  if (data.follow_up_questions && data.follow_up_questions.length > 0) {
    const followUpsEl = document.createElement("div");
    followUpsEl.className = "followups-wrap";

    const chips = data.follow_up_questions
      .slice(0, 3)
      .map(
        (q) => `
        <button class="followup-chip" type="button" data-question="${escapeHtml(q)}">
          <span class="followup-arrow" aria-hidden="true">&rarr;</span>
          <span>${escapeHtml(q)}</span>
        </button>`
      )
      .join("");

    followUpsEl.innerHTML = `
      <div class="followups-label">Related questions</div>
      <div class="followups-list">${chips}</div>
    `;

    followUpsEl.querySelectorAll(".followup-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const q = chip.dataset.question || "";
        if (q) sendQuery(q);
      });
    });

    card.insertAdjacentElement("afterend", followUpsEl);
    followUpsEl.scrollIntoView({ behavior: "smooth", block: "end" });
  } else {
    card.scrollIntoView({ behavior: "smooth", block: "end" });
  }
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
    loadingCard.classList.add("is-error");
    loadingCard.innerHTML = `
      <div class="msg-meta"><span class="msg-role">Rudra</span></div>
      <div class="answer-body"><p>I am having some technical issue right now. You can directly contact <a href="mailto:darshilpatel.ds9472@gmail.com">darshilpatel.ds9472@gmail.com</a> if you have any query.</p></div>
    `;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();
    if (data.nvidia_configured) {
      statusDot.classList.add("is-ok");
      statusText.textContent = "Intelligent Conversational Assistant • Ready";
    } else {
      statusDot.classList.add("is-warn");
      statusText.textContent = "Setup required";
    }
  } catch {
    statusDot.classList.add("is-warn");
    statusText.textContent = "Offline";
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuery(input.value);
});

newThreadBtn.addEventListener("click", () => {
  threadId = createThreadId();
  messagesList.innerHTML = "";
  emptyState.style.display = "block";
  input.focus();
});

closeWidgetBtn.addEventListener("click", () => setWidgetOpen(false));
launcher.addEventListener("click", () => setWidgetOpen(true));
backdropOpenBtn.addEventListener("click", () => setWidgetOpen(true));

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && widget.classList.contains("is-open")) {
    setWidgetOpen(false);
  }
});

document.querySelectorAll(".suggestion-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendQuery(chip.textContent));
});

checkHealth();
