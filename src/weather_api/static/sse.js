// Server-sent events parser for a fetch() response body. EventSource can't POST, so the page reads the
// stream itself. Follows the SSE rules that matter here: events end at a blank line, `data:` lines
// join with newlines, `:` lines are comments, and an event cut off at the end of the stream is dropped.

function parseBlock(block) {
  let type = "message";
  const data = [];
  for (const line of block.split(/\r\n|\n|\r/)) {
    if (line === "" || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") type = value;
    else if (field === "data") data.push(value);
  }
  if (data.length === 0) return null;
  const text = data.join("\n");
  try {
    return { type, data: JSON.parse(text) };
  } catch {
    return { type, data: text };
  }
}

export async function* parseSSE(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.search(/\r\n\r\n|\n\n|\r\r/)) !== -1) {
        const separator = buffer.slice(end).match(/^(\r\n\r\n|\n\n|\r\r)/)[0];
        const event = parseBlock(buffer.slice(0, end));
        buffer = buffer.slice(end + separator.length);
        if (event) yield event;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
