// A stand-in for POST /chat/stream. It replays recorded server-sent events, so every avatar state can be
// shown and tested without a backend or a model. The scenario is picked from the words in the question.
//
// The event contract this page expects (proposed for phase 3a to adopt):
//   event: tool    data: {"name": "geo_search_location" | "weather_get_forecast"}   a tool call started
//   event: reply   data: {"kind": "answer|clarify|refuse|limit|error", "text": "...", "trace_id": "..."}
//   event: error   data: {"message": "..."}                                          the stream itself failed
//   event: done    data: {}                                                          always last
// Each reply carries exactly one `kind`, the same value the graders check.

const frame = (type, data) => `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
const tool = (name) => frame("tool", { name });
const reply = (kind, text) => frame("reply", { kind, text, trace_id: "fake-0001" });
const done = frame("done", {});

const SEARCH = tool("geo_search_location");
const FORECAST = tool("weather_get_forecast");

const SCENARIOS = [
  { when: /xss/i, events: [SEARCH, FORECAST, reply("answer", '<img src=x onerror="window.__xss = 1"> <b>not bold</b>'), done] },
  { when: /crash/i, events: [SEARCH, frame("error", { message: "The weather service is unreachable." })] },
  { when: /slow/i, events: [SEARCH, FORECAST, SEARCH, FORECAST, SEARCH, FORECAST, reply("answer", "Finally: overcast."), done], gap: 600 },
  { when: /springfield/i, events: [SEARCH, reply("clarify", "Several places match: Springfield in Missouri, Massachusetts and Illinois. Which one do you mean?"), done] },
  { when: /poem|joke|stock/i, events: [reply("refuse", "I only answer questions about the weather."), done] },
  { when: /\b30 days\b|\b1900\b/i, events: [reply("limit", "Forecasts cover up to 16 days ahead, so I can't say what the weather will be then."), done] },
  { when: /\berror\b|\bdown\b/i, events: [SEARCH, FORECAST, reply("error", "Weather data is unavailable right now. Please try again in a few minutes."), done] },
  { when: /./, events: [SEARCH, FORECAST, reply("answer", "Tomorrow in Puławy: light drizzle, -3.0 °C to 2.1 °C, 1.3 mm of rain (66%), wind up to 14 km/h."), done] },
];

// Cut every frame in two, so the parser is always exercised across a chunk boundary.
function chunks(events) {
  return events.flatMap((text) => {
    const middle = Math.floor(text.length / 2);
    return [text.slice(0, middle), text.slice(middle)];
  });
}

const sleep = (ms, signal) =>
  new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    });
  });

export function fakeChatStream(request, signal, { gap = 120 } = {}) {
  const scenario = SCENARIOS.find((candidate) => candidate.when.test(request.message));
  const delay = scenario.gap ?? gap;
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      try {
        for (const piece of chunks(scenario.events)) {
          await sleep(delay / 2, signal);
          controller.enqueue(encoder.encode(piece));
        }
        controller.close();
      } catch (error) {
        controller.error(error);
      }
    },
  });
  return Promise.resolve({ ok: true, status: 200, body: stream });
}
