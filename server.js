// Small relay: Janitor AI (browser) -> this server -> NVIDIA NIM API.
// NVIDIA sends no CORS headers, so the browser cannot call it directly.
// This server adds the CORS headers and passes the request through, including streamed replies.
//
// Design rule: the relay changes as little as possible.
// The request body from Janitor goes to NVIDIA unchanged, except the optional
// "no thinking" flag below. No reasoning_effort, no thinking_token_budget,
// no low_effort, no automatic continuation, no rewrite of the answer.
//
// The NVIDIA call uses node:https (HTTP/1.1) on purpose.
// Node's fetch (undici) sometimes negotiates HTTP/2 with NVIDIA and then hangs
// with "UND_ERR_HEADERS_TIMEOUT HTTP/2". HTTP/1.1 does not have that problem.
import http from "node:http";
import https from "node:https";
import dns from "node:dns";

// Some hosts (cloud containers) have a broken IPv6 route. Try IPv4 first.
dns.setDefaultResultOrder("ipv4first");

const PORT = process.env.PORT || 3000;
const BASE = (process.env.NVIDIA_BASE || "https://integrate.api.nvidia.com/v1").replace(/\/+$/, "");
const UPSTREAM = `${BASE}/chat/completions`;
const UPSTREAM_URL = new URL(UPSTREAM);
const UPSTREAM_PATH = `${UPSTREAM_URL.pathname}${UPSTREAM_URL.search}`;
const MODELS_PATH = `${UPSTREAM_URL.pathname.replace(/\/chat\/completions\/?$/, "")}/models`;
const transport = UPSTREAM_URL.protocol === "http:" ? http : https;

// THINK_MODE in Render:
//   "off"  (default) -> add chat_template_kwargs.enable_thinking=false, so a
//                       reasoning model answers directly in roleplay chats.
//                       If NVIDIA refuses the field (400/404/422), the relay
//                       retries the same request unchanged.
//   "keep"           -> never touch the request. Send exactly what Janitor sent.
//
// The old code added thinking_token_budget, reasoning_effort and low_effort to
// every model. Those fields are not understood by every model. A budget that
// stops the thinking can make the model continue without a real answer, and
// an unknown field can be applied in wrong ways. They are gone on purpose.
const THINK_MODE = (process.env.THINK_MODE || "off").toLowerCase();

// Wait this long for NVIDIA to start the answer. Default 240 s.
const FIRST_BYTE_MS = Number(process.env.FIRST_BYTE_MS ?? 240) * 1000;
// Wait this long for the first visible text in a streamed answer. Default 120 s.
// A stream with no text (only thinking) shows as "No response from bot" in Janitor.
const FIRST_CONTENT_MS = Number(process.env.FIRST_CONTENT_MS ?? 120) * 1000;
// If a streamed reply sends nothing for this long, close it cleanly.
// Default 90 s. Janitor keeps the text it already got. No continuation is added.
const IDLE_STREAM_MS = Number(process.env.IDLE_STREAM_MS ?? 90) * 1000;

// Janitor sometimes sends a small max_tokens (often 300). That hard limit makes the model
// stop after a few lines, and no prompt can beat it. Raise it to at least this
// value. When Janitor sends no max_tokens, leave it out: the model uses its own
// default (16384 for nemotron-3.5-super-vl). A reasoning model shares this
// budget between thinking and the answer. Set MIN_MAX_TOKENS=0 to turn this off.
const MIN_MAX_TOKENS = Number(process.env.MIN_MAX_TOKENS ?? 4096);

// Returns the body with max_tokens raised to MIN_MAX_TOKENS when Janitor sent a
// smaller value. A missing max_tokens stays missing. Otherwise returns the body
// unchanged.
function withMinMaxTokens(raw) {
  if (!(MIN_MAX_TOKENS > 0)) return raw;
  let json;
  try {
    json = JSON.parse(raw);
  } catch {
    return raw;
  }
  if (!json || typeof json !== "object") return raw;
  const cur = Number(json.max_tokens);
  if (!Number.isFinite(cur) || cur <= 0) return raw;
  if (cur >= MIN_MAX_TOKENS) return raw;
  json.max_tokens = MIN_MAX_TOKENS;
  return JSON.stringify(json);
}

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

// --- Vigia: o servidor testa os modelos sozinho, em ciclos, e guarda o resultado ---
// Abre /watch para ver. A pagina recarrega-se sozinha e mantem o servico acordado.
const KIMI_MODEL = "moonshotai/kimi-k3.1-pro";
const WATCH_MODELS = [
  "nvidia/nemotron-3.5-lightning-30b-a3b",
  KIMI_MODEL,
  "z-ai/glm-5.3-flash",
  "minimaxai/minimax-m3.1-flash",
  "stepfun-ai/step-5-preview",
  "nvidia/nemotron-3.5-super-vl-120b-a12b",
  "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
  "qwen/qwen4-35b-a3b",
  "nvidia/nemotron-3.5-bolt-e4b",
  "google/gemma-3-12b-it",
];
const WATCH_EVERY_MS = 10 * 60 * 1000; // um ciclo a cada 10 minutos
const watchState = { running: false, lastRun: 0, kimiOk: false, results: [], history: [] };

// Returns the same request with thinking off, or null when nothing should change.
function withThinkOff(raw) {
  if (THINK_MODE !== "off") return null;
  let json;
  try {
    json = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!json || typeof json !== "object") return null;
  const ct = { ...(json.chat_template_kwargs || {}) };
  if (ct.enable_thinking === false) return null;
  ct.enable_thinking = false;
  const out = { ...json, chat_template_kwargs: ct };
  // Nemotron 3.x also has a top-level reasoning_effort field. "none" turns
  // thinking off. Only add it when Janitor did not send its own value.
  if (/nemotron-3/i.test(json.model || "") && json.reasoning_effort === undefined) {
    out.reasoning_effort = "none";
  }
  return JSON.stringify(out);
}

// The requests to try, best first. Only two at most: "sem pensar" and the original.
function candidatesFor(raw) {
  const list = [];
  const off = withThinkOff(raw);
  if (off && off !== raw) list.push({ label: "sem pensar", body: off });
  list.push({ label: "original", body: raw });
  return list;
}

// One HTTP/1.1 request to NVIDIA. Resolves with the response stream.
// timeoutMs = time until NVIDIA sends the response headers.
function upstream(path, method, body, key, timeoutMs = FIRST_BYTE_MS) {
  return new Promise((resolve, reject) => {
    const headers = {
      Accept: "text/event-stream, application/json",
      "Accept-Encoding": "identity",
      "User-Agent": "nemotron-janitor-proxy/2.0",
    };
    if (key) headers.Authorization = `Bearer ${key}`;
    if (body) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = Buffer.byteLength(body);
    }
    const options = {
      protocol: UPSTREAM_URL.protocol,
      hostname: UPSTREAM_URL.hostname,
      path,
      method,
      headers,
    };
    if (UPSTREAM_URL.port) options.port = UPSTREAM_URL.port;

    let settled = false;
    let timer = null;
    const req = transport.request(options, (res) => {
      settled = true;
      clearTimeout(timer);
      resolve(res);
    });
    timer = setTimeout(() => {
      if (settled) return;
      req.destroy(new Error(`no response from NVIDIA after ${timeoutMs / 1000} s`));
    }, timeoutMs);
    req.on("error", (err) => {
      clearTimeout(timer);
      if (settled) return;
      settled = true;
      reject(err);
    });
    if (body) req.write(body);
    req.end();
  });
}

// The real reason of a failed call is in err.cause, not in err.message.
function causeOf(err) {
  const c = (err && err.cause) || err;
  if (!c) return "unknown error";
  const parts = [c.code, c.message].filter(Boolean);
  for (const e of c.errors || []) parts.push(e.code || e.message);
  return parts.join(" ") || String(c);
}

// A proper end for an SSE reply, so Janitor stops loading and keeps the text.
function finishChunk() {
  return `data: {"id":"relay","object":"chat.completion.chunk","created":${Math.floor(Date.now() / 1000)},"model":"relay","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`;
}

// Finds "data: [DONE]" even when the marker is split across two chunks.
function doneScanner() {
  let tail = "";
  return (chunk) => {
    const s = tail + chunk.toString("utf8");
    tail = s.slice(-32);
    return s.includes("data: [DONE]");
  };
}

// Waits for the first visible text ("content") in a streamed reply.
// Reasoning-only streams (delta.reasoning_content) have no "content" and look
// empty to Janitor ("No response from bot"). On a stream with no text we return
// hasContent=false, so the caller can try the next mode.
function peekStream(up, timeoutMs) {
  return new Promise((resolve) => {
    const chunks = [];
    let bytes = 0;
    let contentSeen = false;
    let finish = null;
    let tail = "";
    let done = false;
    let timer = null;

    const stop = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      up.off("data", onData);
      up.off("end", stop);
      up.off("close", stop);
      up.off("error", stop);
      up.pause();
      resolve({ chunks, hasContent: contentSeen, bytes, finish });
    };
    const onData = (chunk) => {
      chunks.push(chunk);
      bytes += chunk.length;
      const text = chunk.toString("utf8");
      tail = (tail + text).slice(-256);
      const m = tail.match(/"finish_reason"\s*:\s*"([^"]+)"/);
      if (m) finish = m[1];
      if (/"content"\s*:\s*"[^"]/.test(tail)) contentSeen = true;
      if (contentSeen || /data: \[DONE\]/.test(text)) stop();
    };
    up.on("data", onData);
    up.on("end", stop);
    up.on("close", stop);
    up.on("error", stop);
    timer = setTimeout(stop, timeoutMs);
  });
}

// Sends one streamed answer from NVIDIA to the browser, byte for byte.
// Resolves when the answer is over. Never asks for a continuation.
// buffered = chunks already read by peekStream, sent first.
function streamReply(up, res, buffered = []) {
  res.writeHead(up.statusCode || 502, {
    ...CORS,
    "Content-Type": up.headers["content-type"] || "application/json",
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
  });
  return new Promise((resolve) => {
    let done = false;
    let idle = null;
    let sawDone = false;
    let bytes = 0;
    let seenFinish = null;
    let contentSeen = false;
    let tail = "";
    const started = Date.now();
    const scan = doneScanner();
    const clientGone = () => res.destroyed || res.writableEnded;

    const finish = (why) => {
      if (done) return;
      done = true;
      clearTimeout(idle);
      if (why !== "fim normal") up.destroy();
      // Only add an end marker when NVIDIA did not send one. Never twice.
      if (!sawDone && !clientGone()) {
        try {
          res.write(finishChunk());
        } catch {
          // The browser is already gone.
        }
      }
      try {
        res.end();
      } catch {
        // Already closed.
      }
      const note = seenFinish ? ` finish_reason=${seenFinish}` : "";
      console.log("Fim da resposta:", why, `${bytes} bytes em ${Date.now() - started} ms${note}`);
      if (!contentSeen) {
        console.warn(
          "A resposta nao teve texto visivel (so pensamento ou vazia). O Janitor mostra \"No response from bot\" neste caso. Usa outro modelo ou define THINK_MODE=keep."
        );
      } else if (seenFinish === "length") {
        console.warn(
          `A resposta parou pelo limite de tokens (finish_reason=length) com max_tokens=${MIN_MAX_TOKENS}. Se o modo usado foi "original", o modelo gastou parte do limite a pensar. Poe THINK_MODE=off, usa outro modelo, ou sobe MIN_MAX_TOKENS no Render.`
        );
      }
      resolve();
    };

    const arm = () => {
      clearTimeout(idle);
      if (IDLE_STREAM_MS > 0) {
        idle = setTimeout(() => finish(`NVIDIA calou-se ${IDLE_STREAM_MS / 1000} s`), IDLE_STREAM_MS);
      }
    };

    const handleChunk = (chunk) => {
      if (clientGone()) return finish("cliente fechou");
      bytes += chunk.length;
      const text = chunk.toString("utf8");
      tail = (tail + text).slice(-256);
      const m = tail.match(/"finish_reason"\s*:\s*"([^"]+)"/);
      if (m) seenFinish = m[1];
      if (/"content"\s*:\s*"[^"]/.test(tail)) contentSeen = true;
      if (scan(chunk)) sawDone = true;
      try {
        res.write(chunk);
      } catch {
        return finish("erro a escrever");
      }
      arm();
    };

    up.on("data", handleChunk);
    up.on("end", () => finish("fim normal"));
    up.on("close", () => finish("ligacao fechada"));
    up.on("error", (err) => {
      console.error("Stream failed:", causeOf(err));
      finish("erro");
    });
    res.on("close", () => {
      if (!done) finish("cliente fechou");
    });
    for (const c of buffered) handleChunk(c);
    up.resume();
    arm();
  });
}

// Non-streamed JSON reply: pass it through unchanged.
function pipeJson(up, res) {
  res.writeHead(up.statusCode || 502, {
    ...CORS,
    "Content-Type": up.headers["content-type"] || "application/json",
  });
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      try {
        res.end();
      } catch {
        // Already closed.
      }
      resolve();
    };
    up.on("data", (chunk) => {
      try {
        res.write(chunk);
      } catch {
        up.destroy();
        finish();
      }
    });
    up.on("end", finish);
    up.on("error", (err) => {
      console.error("Upstream failed:", causeOf(err));
      finish();
    });
    up.on("close", finish);
    res.on("close", () => {
      up.destroy();
      finish();
    });
  });
}

// Reads a whole response body as text.
async function readAll(stream) {
  const parts = [];
  for await (const chunk of stream) parts.push(chunk);
  return Buffer.concat(parts).toString("utf8");
}

// Pede uma resposta curta a um modelo. Devolve o estado e o tempo ate ao 1.o pedaco.
async function testModelOnce(model, key, path = UPSTREAM_PATH) {
  const t0 = Date.now();
  try {
    const payload = { model, messages: [{ role: "user", content: "hi" }], max_tokens: 8, stream: true };
    const up = await upstream(path, "POST", JSON.stringify(payload), key);
    let firstChunkMs = null;
    for await (const _chunk of up) {
      if (firstChunkMs === null) firstChunkMs = Date.now() - t0;
      break;
    }
    up.destroy();
    return { model, status: up.statusCode, firstChunkMs, ms: Date.now() - t0 };
  } catch (err) {
    return { model, ms: Date.now() - t0, cause: causeOf(err) };
  }
}

// Um ciclo completo do vigia.
async function runWatch() {
  const key = process.env.NVIDIA_API_KEY;
  if (!key || watchState.running) return;
  watchState.running = true;
  try {
    const results = await Promise.all(WATCH_MODELS.map((m) => testModelOnce(m, key)));
    watchState.results = results;
    watchState.lastRun = Date.now();
    const kimi = results.find((r) => r.model === KIMI_MODEL);
    const ok = !!(kimi && kimi.status === 200 && kimi.firstChunkMs !== null);
    if (ok) watchState.kimiOk = true;
    watchState.history.unshift({ at: new Date().toISOString(), kimiOk: ok });
    watchState.history = watchState.history.slice(0, 20);
    console.log("Vigia:", JSON.stringify(results));
  } catch (err) {
    console.error("Vigia falhou:", causeOf(err));
  } finally {
    watchState.running = false;
  }
}
runWatch();
setInterval(runWatch, WATCH_EVERY_MS);

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, CORS);
    res.end();
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/test")) {
    // Small chat request, made by the server itself, to test the NVIDIA key and a model.
    // Open /test?model=nvidia/nemotron-3.5-lightning-30b-a3b in the browser.
    const key = process.env.NVIDIA_API_KEY;
    if (!key) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "NVIDIA_API_KEY is not set in Render" }));
      return;
    }
    const q = new URL(req.url, "http://x").searchParams;
    const model = q.get("model") || "nvidia/nemotron-3.5-lightning-30b-a3b";
    const useStream = q.get("stream") === "1";
    const started = Date.now();
    try {
      const payload = {
        model,
        messages: [{ role: "user", content: "Say hi in 3 words." }],
        max_tokens: 64,
      };
      if (useStream) payload.stream = true;
      const list = candidatesFor(JSON.stringify(payload));
      let last = null;
      let text = "";
      let status = 0;
      let label = "";
      for (let i = 0; i < list.length; i++) {
        const up = await upstream(UPSTREAM_PATH, "POST", list[i].body, key);
        status = up.statusCode;
        label = list[i].label;
        text = await readAll(up);
        last = up;
        if (status < 400) break;
        const isLast = i === list.length - 1;
        if (![400, 404, 422].includes(status) || isLast) break;
      }
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          model,
          stream: useStream,
          think: THINK_MODE,
          mode: label,
          status,
          ms: Date.now() - started,
          contentType: last && last.headers["content-type"],
          thinkTags: /<think>|<\/think>/.test(text),
          body: text.slice(0, 1500),
        })
      );
    } catch (err) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ model, ms: Date.now() - started, cause: causeOf(err) }));
    }
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/status")) {
    res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify(watchState, null, 2));
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/watch")) {
    const rows = watchState.results
      .map((r) => {
        const ok = r.status === 200 && r.firstChunkMs !== null;
        const what = ok ? `funciona (${r.firstChunkMs} ms ate a 1.a palavra)` : r.cause || `estado ${r.status}`;
        return `<tr><td>${r.model}</td><td class="${ok ? "ok" : "bad"}">${ok ? "SIM" : "nao"}</td><td>${what}</td></tr>`;
      })
      .join("");
    const when = watchState.lastRun ? new Date(watchState.lastRun).toLocaleString("pt-PT") : "ainda a testar...";
    const top = watchState.kimiOk
      ? "<h1 class=\"ok\">O Kimi ja funciona!</h1><p>Poe <b>moonshotai/kimi-k3.1-pro</b> no Model Name do Janitor.</p>"
      : "<h1>Ainda a tentar o Kimi</h1><p>O servidor testa sozinho a cada 10 minutos. Deixa esta pagina aberta.</p>";
    res.writeHead(200, { ...CORS, "Content-Type": "text/html; charset=utf-8" });
    res.end(`<!doctype html><html lang="pt"><head><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Vigia</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;padding:20px;max-width:640px;margin:auto}h1{font-size:20px}td,th{text-align:left;padding:6px 8px;font-size:13px;border-bottom:1px solid #333}.ok{color:#4ade80}.bad{color:#f87171}p{font-size:14px;color:#aaa}</style></head>
<body>${top}<p>Ultimo teste: ${when}</p><table><tr><th>Modelo</th><th>Funciona</th><th>Resultado</th></tr>${rows}</table></body></html>`);
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/models-test")) {
    // Tests a few models at the same time. Open /models-test in the browser.
    const key = process.env.NVIDIA_API_KEY;
    if (!key) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "NVIDIA_API_KEY is not set in Render" }));
      return;
    }
    const list = [
      "nvidia/nemotron-3.5-lightning-30b-a3b",
      "moonshotai/kimi-k3.1-pro",
      "z-ai/glm-5.3-flash",
      "qwen/qwen4-35b-a3b",
      "nvidia/nemotron-3.5-bolt-e4b",
    ];
    const started = Date.now();
    const results = await Promise.all(list.map((m) => testModelOnce(m, key)));
    res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ ms: Date.now() - started, results }, null, 2));
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/debug")) {
    // Tries to reach NVIDIA from this server, to show why a request fails.
    try {
      const up = await upstream(MODELS_PATH, "GET", null, null);
      up.resume();
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ reachable: true, status: up.statusCode, protocol: "http/1.1", upstream: UPSTREAM }));
    } catch (err) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ reachable: false, cause: causeOf(err), upstream: UPSTREAM }));
    }
    return;
  }

  if (req.method === "GET") {
    res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, upstream: UPSTREAM, think: THINK_MODE }));
    return;
  }

  if (req.method !== "POST") {
    res.writeHead(405, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Use POST" }));
    return;
  }

  // Read the body from Janitor.
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  let body = Buffer.concat(chunks).toString("utf8");

  // Optional: keep the key on the server. Set NVIDIA_API_KEY in Render.
  // If it is set, the key typed in Janitor is ignored.
  const serverKey = process.env.NVIDIA_API_KEY;
  const clientKey = (req.headers["authorization"] || "").replace(/^Bearer\s+/i, "").trim();
  const key = serverKey || clientKey;
  if (!key) {
    res.writeHead(401, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "No NVIDIA API key" }));
    return;
  }

  // Optional: force one model. Set NVIDIA_MODEL in Render.
  if (process.env.NVIDIA_MODEL) {
    try {
      const json = JSON.parse(body);
      json.model = process.env.NVIDIA_MODEL;
      body = JSON.stringify(json);
    } catch {
      // Body is not JSON; send it unchanged.
    }
  }

  // Raise a small max_tokens so the answer has room to finish.
  let maxTokensNote = "(nao enviado)";
  try {
    const j = JSON.parse(body);
    const before = j.max_tokens ?? "(nao enviado)";
    const fixed = withMinMaxTokens(body);
    if (fixed !== body) {
      body = fixed;
      maxTokensNote = `${before} -> ${MIN_MAX_TOKENS}`;
    } else {
      maxTokensNote = `${before}` + (j.max_tokens ? "" : " (usa o valor do modelo)");
    }
  } catch {
    // Body is not JSON; send it unchanged.
  }

  // Show how Janitor set the answer. Useful when the reply stops too soon.
  try {
    const j = JSON.parse(body);
    console.log(
      "Pedido:",
      `modelo=${j.model}`,
      `max_tokens=${maxTokensNote}`,
      `temperatura=${j.temperature ?? "(nao enviada)"}`,
      `top_p=${j.top_p ?? "(nao enviado)"}`,
      `stream=${j.stream ?? false}`,
      `mensagens=${Array.isArray(j.messages) ? j.messages.length : "?"}`
    );
  } catch {
    // Body is not JSON. Nothing to show.
  }

  const candidates = candidatesFor(body);
  console.log("THINK_MODE=", THINK_MODE, "| modos a tentar:", candidates.map((c) => c.label).join(" -> "));
  try {
    let chosen = null;
    for (let i = 0; i < candidates.length; i++) {
      const r = await upstream(UPSTREAM_PATH, "POST", candidates[i].body, key);
      if (r.statusCode >= 400) {
        const errText = await readAll(r);
        const isLast = i === candidates.length - 1;
        if (!isLast && [400, 404, 422].includes(r.statusCode)) {
          console.log("Recusado:", candidates[i].label, r.statusCode, errText.slice(0, 200));
          continue;
        }
        res.writeHead(r.statusCode, { ...CORS, "Content-Type": r.headers["content-type"] || "application/json" });
        res.end(errText);
        return;
      }
      const ct = r.headers["content-type"] || "application/json";
      if (/text\/event-stream/i.test(ct)) {
        const peek = await peekStream(r, FIRST_CONTENT_MS);
        if (peek.hasContent) {
          chosen = { up: r, used: candidates[i], sse: true, buffered: peek.chunks };
          break;
        }
        console.warn(
          "Stream sem texto visivel:",
          candidates[i].label,
          `(${peek.bytes} bytes, finish_reason=${peek.finish || "?"}).` +
            (i < candidates.length - 1 ? " A tentar o proximo modo." : "")
        );
        r.destroy();
        continue;
      }
      chosen = { up: r, used: candidates[i], sse: false, buffered: [] };
      break;
    }

    if (!chosen) {
      res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          error: "No response from bot",
          detail: `NVIDIA sent a stream with no text content (thinking only or empty). Tried: ${candidates.map((c) => c.label).join(", ")}. THINK_MODE=${THINK_MODE}. Try another model, or set THINK_MODE=keep.`,
          model: (() => { try { return JSON.parse(body).model; } catch { return undefined; } })(),
        })
      );
      return;
    }

    console.log("Modo usado:", chosen.used.label);
    if (chosen.sse) {
      await streamReply(chosen.up, chosen.res, chosen.buffered);
    } else {
      await pipeJson(chosen.up, chosen.res);
    }
  } catch (err) {
    console.error("Upstream failed:", causeOf(err));
    if (res.headersSent) {
      try {
        res.end();
      } catch {
        // Already closed.
      }
      return;
    }
    res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Upstream failed", detail: causeOf(err) }));
  }
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Relay on port ${PORT} -> ${UPSTREAM} (THINK_MODE=${THINK_MODE})`);
});
