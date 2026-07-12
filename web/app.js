const state = {
  sessions: [],
  current: null,
  config: null,
  skills: [],
  busy: false,
};

const el = {
  historyList: document.querySelector("#historyList"),
  messageList: document.querySelector("#messageList"),
  messageScroll: document.querySelector("#messageScroll"),
  welcomeView: document.querySelector("#welcomeView"),
  conversationTitle: document.querySelector("#conversationTitle"),
  runtimeLabel: document.querySelector("#runtimeLabel"),
  providerLabel: document.querySelector("#providerLabel"),
  skillCount: document.querySelector("#skillCount"),
  composerForm: document.querySelector("#composerForm"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  newChatButton: document.querySelector("#newChatButton"),
  skillsDialog: document.querySelector("#skillsDialog"),
  skillsGrid: document.querySelector("#skillsGrid"),
  skillsButton: document.querySelector("#skillsButton"),
  detailsButton: document.querySelector("#detailsButton"),
  closeSkills: document.querySelector("#closeSkills"),
  sidebar: document.querySelector("#sidebar"),
  sidebarScrim: document.querySelector("#sidebarScrim"),
  openSidebar: document.querySelector("#openSidebar"),
  closeSidebar: document.querySelector("#closeSidebar"),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `请求失败 (${response.status})`);
  return payload;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(date);
}

function setBusy(busy) {
  state.busy = busy;
  el.messageInput.disabled = false;
  el.sendButton.disabled = busy || !el.messageInput.value.trim();
  el.messageInput.placeholder = busy ? "Agent 正在回答，你可以先编辑下一条消息…" : "给 Agent 发送消息…";
  el.runtimeLabel.textContent = busy ? "模型正在思考并调用工具…" : `${state.config?.model || "本地 Agent"} · 已连接`;
}

function renderHistory() {
  el.historyList.replaceChildren();
  if (!state.sessions.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = "暂无历史记录。发送第一条消息后，会话会保存在这里。";
    el.historyList.append(empty);
    return;
  }
  for (const session of state.sessions) {
    const button = document.createElement("button");
    button.className = `history-item${state.current?.session_id === session.session_id ? " active" : ""}`;
    button.type = "button";
    const title = document.createElement("span");
    title.className = "history-title";
    title.textContent = session.title || "新对话";
    const meta = document.createElement("span");
    meta.className = "history-meta";
    meta.textContent = `${formatTime(session.updated_at)} · ${session.turn_count || 0} 轮`;
    button.append(title, meta);
    button.addEventListener("click", () => selectSession(session.session_id));
    el.historyList.append(button);
  }
}

function evidenceNode(artifacts = {}) {
  const entries = [
    ["可视化轨迹", artifacts.trace_html],
    ["完整消息", artifacts.messages_json],
    ["工具结果", artifacts.tool_messages_json],
    ["运行 Trace", artifacts.trace_json],
    ["记忆召回", artifacts.selected_memory_json],
  ].filter(([, value]) => value);
  if (!entries.length) return null;
  const details = document.createElement("details");
  details.className = "evidence";
  const summary = document.createElement("summary");
  summary.textContent = "查看 Agent 内部证据";
  const links = document.createElement("div");
  links.className = "evidence-links";
  for (const [label, href] of entries) {
    const link = document.createElement("a");
    link.href = href;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = label;
    links.append(link);
  }
  details.append(summary, links);
  return details;
}

function messageNode(message, thinking = false) {
  const row = document.createElement("article");
  row.className = `message-row ${message.role}${thinking ? " thinking" : ""}`;
  if (message.role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "A";
    row.append(avatar);
  }
  const main = document.createElement("div");
  main.className = "message-main";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  if (thinking) {
    const text = document.createElement("span");
    text.textContent = "正在分析任务";
    const dots = document.createElement("span");
    dots.className = "thinking-dots";
    dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
    bubble.append(text, dots);
  } else {
    bubble.textContent = message.content || "";
  }
  main.append(bubble);
  if (!thinking && message.role === "assistant") {
    const meta = document.createElement("div");
    meta.className = "message-meta";
    for (const tool of message.tools || []) {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.textContent = `⌘ ${tool}`;
      meta.append(chip);
    }
    if (message.status && message.status !== "success") {
      const chip = document.createElement("span");
      chip.className = "tool-chip error-chip";
      chip.textContent = message.status;
      meta.append(chip);
    }
    if (meta.childNodes.length) main.append(meta);
    const evidence = evidenceNode(message.artifacts);
    if (evidence) main.append(evidence);
  }
  row.append(main);
  return row;
}

function renderMessages() {
  const messages = state.current?.messages || [];
  el.welcomeView.hidden = messages.length > 0;
  el.messageList.classList.toggle("visible", messages.length > 0);
  el.messageList.replaceChildren(...messages.map((message) => messageNode(message)));
  el.conversationTitle.textContent = state.current?.title || "新对话";
  requestAnimationFrame(() => { el.messageScroll.scrollTop = el.messageScroll.scrollHeight; });
}

async function loadSessions(selectLatest = true) {
  const payload = await api("/api/sessions");
  state.sessions = payload.sessions || [];
  renderHistory();
  if (selectLatest && !state.current && state.sessions.length) await selectSession(state.sessions[0].session_id);
}

async function selectSession(sessionId) {
  state.current = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
  renderHistory();
  renderMessages();
  closeSidebar();
}

async function createSession() {
  state.current = await api("/api/sessions", { method: "POST", body: "{}" });
  await loadSessions(false);
  renderHistory();
  renderMessages();
  return state.current;
}

function startNewChat() {
  state.current = null;
  el.conversationTitle.textContent = "新对话";
  el.welcomeView.hidden = false;
  el.messageList.classList.remove("visible");
  el.messageList.replaceChildren();
  renderHistory();
  closeSidebar();
  el.messageInput.focus();
}

async function sendMessage(text) {
  if (state.busy || !text.trim()) return;
  if (!state.current) await createSession();
  const sessionId = state.current.session_id;
  const optimistic = { role: "user", content: text.trim(), timestamp: new Date().toISOString() };
  state.current.messages = [...(state.current.messages || []), optimistic];
  renderMessages();
  const thinking = messageNode({ role: "assistant", content: "" }, true);
  el.messageList.append(thinking);
  el.messageScroll.scrollTop = el.messageScroll.scrollHeight;
  setBusy(true);
  try {
    const payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
      method: "POST",
      body: JSON.stringify({ message: text.trim() }),
    });
    if (state.current?.session_id === sessionId) state.current = payload.session;
    await loadSessions(false);
    renderHistory();
    if (state.current?.session_id === sessionId) renderMessages();
  } catch (error) {
    thinking.remove();
    if (state.current?.session_id === sessionId) {
      state.current.messages.push({ role: "assistant", content: `请求失败：${error.message}`, status: "error", tools: [] });
      renderMessages();
    }
  } finally {
    setBusy(false);
    el.messageInput.focus();
  }
}

function renderSkills() {
  el.skillsGrid.replaceChildren();
  state.skills.forEach((item, index) => {
    const fn = item.function || {};
    const card = document.createElement("article");
    card.className = "skill-card";
    const count = document.createElement("span");
    count.className = "skill-index";
    count.textContent = String(index + 1).padStart(2, "0");
    const name = document.createElement("strong");
    name.textContent = fn.name || "unknown";
    const description = document.createElement("p");
    description.textContent = fn.description || "暂无说明";
    card.append(count, name, description);
    el.skillsGrid.append(card);
  });
}

function openSkills() { renderSkills(); el.skillsDialog.showModal(); }
function openSidebar() { el.sidebar.classList.add("open"); el.sidebarScrim.classList.add("open"); }
function closeSidebar() { el.sidebar.classList.remove("open"); el.sidebarScrim.classList.remove("open"); }

el.composerForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.busy) return;
  const value = el.messageInput.value;
  el.messageInput.value = "";
  el.messageInput.style.height = "auto";
  sendMessage(value);
});
el.messageInput.addEventListener("input", () => {
  el.messageInput.style.height = "auto";
  el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 150)}px`;
  el.sendButton.disabled = state.busy || !el.messageInput.value.trim();
});
el.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    el.composerForm.requestSubmit();
  }
});
el.newChatButton.addEventListener("click", startNewChat);
el.skillsButton.addEventListener("click", openSkills);
el.detailsButton.addEventListener("click", openSkills);
el.closeSkills.addEventListener("click", () => el.skillsDialog.close());
el.openSidebar.addEventListener("click", openSidebar);
el.closeSidebar.addEventListener("click", closeSidebar);
el.sidebarScrim.addEventListener("click", closeSidebar);
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    el.messageInput.value = button.dataset.prompt || "";
    el.messageInput.dispatchEvent(new Event("input"));
    el.messageInput.focus();
  });
});

async function bootstrap() {
  try {
    const [config, skills] = await Promise.all([api("/api/config"), api("/api/skills")]);
    state.config = config;
    state.skills = skills.skills || [];
    el.skillCount.textContent = `${state.skills.length} 个 Skills`;
    el.providerLabel.textContent = `${config.provider || "SerpApi"} · 长期记忆开启`;
    el.runtimeLabel.textContent = `${config.model} · 已连接`;
    await loadSessions(true);
  } catch (error) {
    el.runtimeLabel.textContent = `连接失败：${error.message}`;
  }
  setBusy(false);
}

bootstrap();
