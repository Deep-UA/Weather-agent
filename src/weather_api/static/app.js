// The chat page. Answers are written with textContent only, never innerHTML: the text comes from a model
// and from tools, so it is untrusted. The avatar shows the `kind` of the agent's reply.
import { fakeChatStream } from "./fake-stream.js";
import { parseSSE } from "./sse.js";

// The page talks to the service's /chat/stream. `?source=fake` replays recorded events instead (tests, mock-ups).
const DEFAULT_SOURCE = "live";
const HISTORY_TURNS = 10;
const HISTORY_TEXT_CHARS = 2000; // the service rejects a longer turn, which would break every later question
const QUESTIONS = {
  now: "What's the weather now",
  tomorrow: "What's the weather tomorrow",
  weekend: "What's the weather this weekend",
  week: "Give me the forecast for the next 7 days",
};
const TOOL_STATUS = {
  geo_search_location: "Looking up the place…",
  weather_get_forecast: "Getting the forecast…",
};
const AVATAR_LABEL = {
  idle: "idle",
  thinking: "thinking",
  answer: "answered",
  clarify: "needs more information",
  refuse: "can't help with that",
  limit: "can't cover that",
  error: "something went wrong",
};

const params = new URLSearchParams(location.search);
const source = params.get("source") ?? DEFAULT_SOURCE;
const gap = Number(params.get("gap") ?? 120);

const $ = (testid) => document.querySelector(`[data-testid="${testid}"]`);
const avatar = $("avatar");
const chat = $("chat");
const messages = $("messages");
const status = $("status");
const form = $("composer");
const questionInput = $("input");
const placeInput = $("place");
const sendButton = $("send");
const stopButton = $("stop");

let history = [];
let controller = null;
let run = 0; // New chat starts a new run, so a stream that was cut off can't write into the cleared page

function setAvatar(state) {
  avatar.dataset.avatarState = state;
  avatar.setAttribute("aria-label", `Cloud assistant, ${AVATAR_LABEL[state]}`);
}

function setStatus(chatStatus, text) {
  chat.dataset.status = chatStatus;
  if (text !== undefined) status.textContent = text;
  const busy = chatStatus === "streaming";
  sendButton.hidden = busy;
  stopButton.hidden = !busy;
  for (const control of [questionInput, placeInput, ...document.querySelectorAll(".chip")]) control.disabled = busy;
}

function addMessage(role, text, kind) {
  const item = document.createElement("li");
  item.className = "message";
  item.dataset.testid = `message-${role}`;
  item.dataset.role = role;
  if (kind) item.dataset.kind = kind;
  const label = document.createElement("span");
  label.className = "who";
  label.textContent = role === "user" ? "You" : "Cloud";
  const body = document.createElement("p");
  body.textContent = text;
  item.append(label, body);
  messages.append(item);
  item.scrollIntoView({ block: "end" });
}

function openStream(request, signal) {
  if (source === "live") {
    return fetch("/chat/stream", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
      signal,
    });
  }
  return fakeChatStream(request, signal, { gap });
}

async function ask(question) {
  addMessage("user", question);
  setAvatar("thinking");
  setStatus("streaming", "Thinking…");
  controller = new AbortController();
  const mine = ++run;
  const request = {
    message: question,
    timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
    locale: navigator.language,
    ...(placeInput.value.trim() && { place: placeInput.value.trim() }),
    history: history.slice(-HISTORY_TURNS),
  };
  let replied = false;
  try {
    const response = await openStream(request, controller.signal);
    if (!response.ok) throw new Error(`The service answered ${response.status}.`);
    for await (const event of parseSSE(response.body)) {
      if (event.type === "tool") {
        status.textContent = TOOL_STATUS[event.data.name] ?? "Working…";
      } else if (event.type === "reply") {
        replied = true;
        addMessage("agent", event.data.text, event.data.kind);
        history.push({ role: "user", text: question }, { role: "assistant", text: event.data.text.slice(0, HISTORY_TEXT_CHARS) });
        setAvatar(event.data.kind);
        setStatus("streaming", AVATAR_LABEL[event.data.kind]);
      } else if (event.type === "error") {
        throw new Error(event.data.message ?? "The stream failed.");
      }
    }
    if (!replied) throw new Error("The answer was cut off. Please try again.");
    if (mine === run) setStatus("done");
  } catch (error) {
    if (mine !== run) return;
    if (error.name === "AbortError") {
      setAvatar("idle");
      setStatus("stopped", "Stopped.");
    } else {
      addMessage("agent", error.message, "error");
      setAvatar("error");
      setStatus("error", "Something went wrong.");
    }
  } finally {
    controller = null;
    questionInput.focus();
  }
}

function submit(question) {
  const text = question.trim();
  if (text && !controller) ask(text);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = questionInput.value;
  questionInput.value = "";
  submit(text);
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    const place = placeInput.value.trim();
    submit(`${QUESTIONS[chip.dataset.when]}${place ? ` in ${place}` : ""}?`);
  });
}

stopButton.addEventListener("click", () => controller?.abort());

$("new-chat").addEventListener("click", () => {
  controller?.abort();
  run++;
  history = [];
  messages.replaceChildren();
  setAvatar("idle");
  setStatus("idle", "Ask me about the weather.");
  questionInput.focus();
});
