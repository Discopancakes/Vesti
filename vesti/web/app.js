/* Vesti web client. No build step, no framework, no CDN - it has to work offline. */

const $ = (id) => document.getElementById(id);
const els = {
  messages: $("messages"), input: $("input"), send: $("send"), stop: $("stop"),
  conversations: $("conversations"), persona: $("persona"), model: $("model"),
  useTools: $("use-tools"), status: $("status-line"), pill: $("backend-pill"),
  attachments: $("attachments"), fileInput: $("file-input"),
  memoryDialog: $("memory-dialog"), memoryList: $("memory-list"), sidebar: $("sidebar"),
};

const state = {
  conversationId: null,
  streaming: false,
  controller: null,
  pending: [],          // base64 images queued for the next turn
  apiKey: localStorage.getItem("vesti-key") || "",
};

/* ------------------------------------------------------------------ api */

function headers(extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  if (state.apiKey) h["X-API-Key"] = state.apiKey;
  return h;
}

async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: headers(options.headers) });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

/* -------------------------------------------------------------- markdown */

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* Small, dependency-free markdown renderer. Fenced code is extracted first so
   nothing inside it gets treated as markup, and everything is HTML-escaped. */
function renderMarkdown(src) {
  const blocks = [];
  let text = String(src).replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    blocks.push(
      `<pre><code class="lang-${escapeHtml(lang)}">` +
      `${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`
    );
    return `\n\n[[BLOCK${blocks.length - 1}]]\n\n`;
  });

  const inline = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    inline.push(`<code>${escapeHtml(code)}</code>`);
    return `[[INLINE${inline.length - 1}]]`;
  });

  text = escapeHtml(text)
    .replace(/^###### (.*)$/gm, "<h6>$1</h6>")
    .replace(/^##### (.*)$/gm, "<h5>$1</h5>")
    .replace(/^#### (.*)$/gm, "<h4>$1</h4>")
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/^&gt; (.*)$/gm, "<blockquote>$1</blockquote>")
    .replace(/^\s*---+\s*$/gm, "<hr>")
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/~~([^~\n]+)~~/g, "<del>$1</del>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  text = groupLists(text);
  text = text.split(/\n{2,}/).map((chunk) => {
    const trimmed = chunk.trim();
    if (!trimmed) return "";
    // A lone placeholder is block-level; never wrap it in a paragraph.
    if (/^\[\[BLOCK\d+\]\]$/.test(trimmed)) return trimmed;
    if (/^<(h[1-6]|ul|ol|pre|blockquote|hr|table)/.test(trimmed)) return trimmed;
    return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
  }).join("");

  text = text.replace(/\[\[INLINE(\d+)\]\]/g, (_, i) => inline[i]);
  return text.replace(/\[\[BLOCK(\d+)\]\]/g, (_, i) => blocks[i]);
}

function groupLists(text) {
  const out = [];
  let list = null;
  for (const line of text.split("\n")) {
    const ul = line.match(/^\s*[-*+] (.*)$/);
    const ol = line.match(/^\s*\d+\. (.*)$/);
    const kind = ul ? "ul" : ol ? "ol" : null;
    if (kind) {
      if (list !== kind) { if (list) out.push(`</${list}>`); out.push(`<${kind}>`); list = kind; }
      out.push(`<li>${(ul || ol)[1]}</li>`);
    } else {
      if (list) { out.push(`</${list}>`); list = null; }
      out.push(line);
    }
  }
  if (list) out.push(`</${list}>`);
  return out.join("\n");
}

/* ------------------------------------------------------------------- ui */

function addTurn(role) {
  els.messages.querySelector(".welcome")?.remove();
  const turn = document.createElement("div");
  turn.className = `turn ${role}`;
  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "V";
    turn.appendChild(avatar);
  }
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  turn.appendChild(bubble);
  els.messages.appendChild(turn);
  scrollDown();
  return bubble;
}

/* Only auto-scroll when the user is already near the bottom, so reading back
   through a long answer is not yanked away mid-sentence. */
function scrollDown() {
  const nearBottom =
    els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 180;
  if (nearBottom) els.messages.scrollTop = els.messages.scrollHeight;
}

function toolCard(name, args) {
  const card = document.createElement("details");
  card.className = "tool";
  const summary = document.createElement("summary");
  summary.innerHTML =
    `<span>&#9881;</span><span class="tname">${escapeHtml(name)}</span>` +
    `<span class="targs">${escapeHtml(summarizeArgs(args))}</span>` +
    `<span class="tstate">running...</span>`;
  const body = document.createElement("pre");
  card.append(summary, body);
  return card;
}

/* Reasoning models emit a chain of thought. Show it, but folded away --
   it is useful when debugging a wrong answer and noise the rest of the time. */
function reasoningCard() {
  const card = document.createElement("details");
  card.className = "tool reasoning";
  const summary = document.createElement("summary");
  summary.innerHTML =
    `<span>&#128173;</span><span class="tname">thinking</span>` +
    `<span class="tstate">…</span>`;
  const body = document.createElement("pre");
  card.append(summary, body);
  return card;
}

function summarizeArgs(args) {
  if (!args || typeof args !== "object") return "";
  const first = Object.values(args)[0];
  if (typeof first !== "string") return "";
  return first.length > 60 ? first.slice(0, 60) + "..." : first;
}

/* --------------------------------------------------------------- stream */

async function send(text) {
  if (state.streaming) return;
  text = (text ?? els.input.value).trim();
  if (!text && !state.pending.length) return;

  const images = state.pending.slice();
  const userBubble = addTurn("user");
  userBubble.innerHTML = renderMarkdown(text);
  for (const b64 of images) {
    const img = document.createElement("img");
    img.className = "attached-img";
    img.src = `data:image/png;base64,${b64}`;
    userBubble.appendChild(img);
  }

  els.input.value = "";
  autosize();
  state.pending = [];
  renderAttachments();
  setStreaming(true);

  const bubble = addTurn("assistant");
  let answer = document.createElement("div");
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  bubble.append(answer, cursor);

  let buffer = "";
  let openTool = null;
  let thinking = null;
  state.controller = new AbortController();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: headers(),
      signal: state.controller.signal,
      body: JSON.stringify({
        message: text,
        conversation_id: state.conversationId,
        persona: els.persona.value || null,
        model: els.model.value || null,
        use_tools: els.useTools.checked,
        images: images.length ? images : null,
      }),
    });
    if (!res.ok) throw new Error(`server said ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let carry = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      carry += decoder.decode(value, { stream: true });
      // SSE frames are separated by a blank line; the tail may be incomplete.
      const frames = carry.split("\n\n");
      carry = frames.pop();

      for (const frame of frames) {
        if (!frame.startsWith("data:")) continue;
        let event;
        try { event = JSON.parse(frame.slice(5).trim()); } catch { continue; }

        switch (event.type) {
          case "conversation":
            state.conversationId = event.text;
            break;
          case "token":
            buffer += event.text;
            answer.innerHTML = renderMarkdown(buffer);
            scrollDown();
            break;
          case "reasoning":
            if (!thinking) {
              thinking = reasoningCard();
              bubble.insertBefore(thinking, answer);
            }
            thinking.querySelector("pre").textContent += event.text;
            scrollDown();
            break;
          case "tool_start":
            openTool = toolCard(event.text, event.data?.arguments);
            bubble.insertBefore(openTool, cursor);
            // Prose written after a tool call starts a fresh block.
            buffer = "";
            answer = document.createElement("div");
            bubble.insertBefore(answer, cursor);
            scrollDown();
            break;
          case "tool_end": {
            if (openTool) {
              const badge = openTool.querySelector(".tstate");
              badge.textContent = event.data?.ok ? "done" : "failed";
              badge.className = `tstate ${event.data?.ok ? "ok" : "err"}`;
              openTool.querySelector("pre").textContent =
                event.data?.preview || "(no output)";
              if (!event.data?.ok) openTool.open = true;
            }
            openTool = null;
            break;
          }
          case "model": {
            // Show which model the router handed this turn to.
            const tag = document.createElement("div");
            tag.className = "model-tag";
            tag.textContent = event.text;
            tag.title = event.data?.why || "";
            bubble.parentElement.insertBefore(tag, bubble.nextSibling);
            break;
          }
          case "title":
            loadConversations();
            break;
          case "error": {
            const box = document.createElement("div");
            box.className = "error-box";
            box.textContent = event.text;
            bubble.insertBefore(box, cursor);
            break;
          }
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      const box = document.createElement("div");
      box.className = "error-box";
      box.textContent = `Lost the connection: ${err.message}`;
      bubble.appendChild(box);
    }
  } finally {
    cursor.remove();
    if (thinking) thinking.querySelector(".tstate").textContent = "done";
    setStreaming(false);
    loadConversations();
  }
}

function setStreaming(active) {
  state.streaming = active;
  els.send.hidden = active;
  els.stop.hidden = !active;
  if (!active) els.input.focus();
}

/* ------------------------------------------------------------- sidebar */

async function loadConversations() {
  let items = [];
  try { items = await api("/api/conversations"); } catch { return; }
  els.conversations.innerHTML = "";
  for (const item of items) {
    const row = document.createElement("button");
    row.className = "conv" + (item.id === state.conversationId ? " active" : "");
    const label = document.createElement("span");
    label.textContent = item.title;
    const del = document.createElement("button");
    del.className = "del";
    del.textContent = "✕";
    del.title = "Delete";
    del.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/conversations/${item.id}`, { method: "DELETE", headers: headers() });
      if (item.id === state.conversationId) newChat();
      loadConversations();
    };
    row.append(label, del);
    row.onclick = () => openConversation(item.id);
    els.conversations.appendChild(row);
  }
}

async function openConversation(id) {
  const data = await api(`/api/conversations/${id}`);
  state.conversationId = id;
  els.messages.innerHTML = "";
  for (const message of data.messages) {
    const bubble = addTurn(message.role);
    bubble.innerHTML = renderMarkdown(message.content);
  }
  els.messages.scrollTop = els.messages.scrollHeight;
  loadConversations();
}

function newChat() {
  state.conversationId = null;
  els.messages.innerHTML =
    `<div class="welcome"><h1>Running entirely on your machine.</h1>
     <p>No cloud, no API keys, no telemetry. Ask it anything.</p></div>`;
  loadConversations();
  els.input.focus();
}

/* ------------------------------------------------------------ bootstrap */

async function loadHealth() {
  try {
    const health = await api("/api/health");
    els.pill.textContent = health.ok ? health.backend : "offline";
    els.pill.className = `pill ${health.ok ? "ok" : "err"}`;
    els.status.textContent = health.ok
      ? `${health.chat_model} · ${health.tools.length} tools`
      : "model server unreachable";
    els.status.title = health.error || "";
  } catch {
    els.pill.textContent = "offline";
    els.pill.className = "pill err";
    els.status.textContent = "server unreachable";
  }
}

async function loadOptions() {
  try {
    const personas = await api("/api/personas");
    els.persona.innerHTML = personas
      .map((p) =>
        `<option value="${escapeHtml(p.name)}" title="${escapeHtml(p.description)}">` +
        `${escapeHtml(p.label)}</option>`)
      .join("");
  } catch { /* leave the select empty; the server default applies */ }

  try {
    const models = await api("/api/models");
    const options = ['<option value="">default model</option>'];
    for (const name of models.available) {
      options.push(`<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`);
    }
    els.model.innerHTML = options.join("");
  } catch { /* ditto */ }
}

function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = Math.min(els.input.scrollHeight, 220) + "px";
}

function renderAttachments() {
  els.attachments.innerHTML = "";
  state.pending.forEach((b64, index) => {
    const thumb = document.createElement("div");
    thumb.className = "thumb";
    const img = document.createElement("img");
    img.src = `data:image/png;base64,${b64}`;
    const remove = document.createElement("button");
    remove.textContent = "✕";
    remove.onclick = () => { state.pending.splice(index, 1); renderAttachments(); };
    thumb.append(img, remove);
    els.attachments.appendChild(thumb);
  });
}

async function attachFiles(files) {
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/upload", {
      method: "POST",
      body: form,
      headers: state.apiKey ? { "X-API-Key": state.apiKey } : {},
    });
    if (res.ok) {
      const { b64 } = await res.json();
      state.pending.push(b64);
      renderAttachments();
    }
  }
}

async function showMemories() {
  let memories = [];
  try { memories = await api("/api/memories"); } catch { /* render empty below */ }
  els.memoryList.innerHTML = memories.length
    ? ""
    : '<p class="muted">Nothing remembered yet. Tell Vesti something worth keeping.</p>';
  for (const memory of memories) {
    const row = document.createElement("div");
    row.className = "mem";
    const kind = document.createElement("span");
    kind.className = "kind";
    kind.textContent = memory.kind;
    const body = document.createElement("span");
    body.textContent = memory.text;
    const del = document.createElement("button");
    del.className = "del";
    del.textContent = "✕";
    del.onclick = async () => {
      await fetch(`/api/memories/${memory.id}`, { method: "DELETE", headers: headers() });
      showMemories();
    };
    row.append(kind, body, del);
    els.memoryList.appendChild(row);
  }
  els.memoryDialog.showModal();
}

/* ---------------------------------------------------------- listeners */

els.send.onclick = () => send();
els.stop.onclick = () => state.controller?.abort();
$("new-chat").onclick = newChat;
$("toggle-sidebar").onclick = () => els.sidebar.classList.toggle("collapsed");
$("show-memories").onclick = showMemories;
$("attach").onclick = () => els.fileInput.click();
els.fileInput.onchange = (e) => { attachFiles(e.target.files); e.target.value = ""; };

$("toggle-theme").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("vesti-theme", next);
};

els.input.addEventListener("input", autosize);
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
els.input.addEventListener("paste", (e) => {
  const images = [...e.clipboardData.items]
    .filter((item) => item.type.startsWith("image/"))
    .map((item) => item.getAsFile())
    .filter(Boolean);
  if (images.length) { e.preventDefault(); attachFiles(images); }
});
els.messages.addEventListener("click", (e) => {
  const suggestion = e.target.closest(".suggestions button");
  if (suggestion) send(suggestion.dataset.prompt);
});

/* ---------------------------------------------------------------- pwa */

if ("serviceWorker" in navigator) {
  // Registered from the root scope so it controls the whole app.
  navigator.serviceWorker.register("/sw.js").catch(() => {
    /* offline shell is a bonus; the app works fine without it */
  });
}

/* Android/desktop Chrome fires this; iOS does not, and uses Share > Add to
   Home Screen instead, so the button simply stays hidden there. */
let installPrompt = null;
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  installPrompt = e;
  $("install").hidden = false;
});
$("install").onclick = async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  $("install").hidden = true;
};

// Launched from the home-screen "New chat" shortcut.
if (new URLSearchParams(location.search).get("new")) {
  history.replaceState(null, "", "/");
}

document.documentElement.dataset.theme = localStorage.getItem("vesti-theme") || "dark";
loadHealth();
loadOptions();
loadConversations();
setInterval(loadHealth, 30000);
els.input.focus();
