// Small relay: Janitor AI (browser) -> this server -> NVIDIA NIM API.
// NVIDIA sends no CORS headers, so the browser cannot call it directly.
// This server adds the CORS headers and passes the request through, including streamed replies.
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
const transport = UPSTREAM_URL.protocol === "http:" ? http : https;
const IDLE_TIMEOUT_MS = 60000; // no data for 60 s = give up (before the reply starts)
const CHAT_TIMEOUT_MS = 240000; // a slow model may take a while to start
// The reply can also stop in the middle: the model writes a few words and then
// nothing arrives from NVIDIA. Janitor keeps the "loading" dots for minutes.
// So if no data arrives for this long during a streamed reply, the relay closes
// the reply in a clean way and Janitor keeps what it already got.
// IDLE_STREAM_MS = seconds with no data before the reply is closed. Default 30 s.
const IDLE_STREAM_MS = Number(process.env.IDLE_STREAM_MS ?? 30) * 1000;
// Thinking models write long notes before the answer. In a roleplay chat those
// notes waste minutes and derail (physics, Chinese, isotopes).
// THINK_MODE in Render:
//   "low"  (default) -> the model still thinks, but with a ceiling.
//   "off"  -> the model answers with no notes at all.
//   "full" -> old behaviour, as the model decides.
// THINK_BUDGET = how many thinking tokens are allowed. 0 = no ceiling.
// 2048 is a few minutes of thinking on a slow model: real reasoning, not 8 minutes.
// Rough guide: 512 ~ 15 s, 1024 ~ 30 s, 2048 ~ 1 min, 4096 ~ 2-3 min.
const THINK_MODE = (process.env.THINK_MODE || "low").toLowerCase();
const THINK_BUDGET = process.env.THINK_BUDGET === undefined ? 2048 : Number(process.env.THINK_BUDGET);

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

// --- Vigia: o servidor testa os modelos sozinho, em ciclos, e guarda o resultado ---
// Abre /watch para ver. A pagina recarrega-se sozinha e mantem o servico acordado.
const KIMI_MODEL = "moonshotai/kimi-k3.1-pro";
// O primeiro e o controlo: ja sabemos que funciona. Os outros sao candidatos.
// kimi, glm, minimax e stepfun estao quebrados do lado da NVIDIA, mas ficam aqui para ver se voltam.
const WATCH_MODELS = [
  "nvidia/nemotron-3.5-lightning-30b-a3b",
  KIMI_MODEL,
  "z-ai/glm-5.3-flash",
  "minimaxai/minimax-m3.1-flash",
  "stepfun-ai/step-5-preview",
  "nvidia/nemotron-3.5-super-vl-120b-a12b",
  "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
  "qwen/qwen4-35b-a3b",
  "thinkingmachines/inkling-2-mini",
  "thinkingmachines/inkling-2-small",
  "google/gemma-3-12b-it",
  "poolside/laguna-xs-2.1",
];
const WATCH_EVERY_MS = 10 * 60 * 1000; // um ciclo a cada 10 minutos
const watchState = { running: false, lastRun: 0, kimiOk: false, results: [], history: [] };

// Builds the request bodies to try, best first. The extras are fallbacks for
// models that do not know some of these fields.
// NVIDIA documents these fields: reasoning_effort (low/medium/high),
// chat_template_kwargs.enable_thinking, chat_template_kwargs.low_effort and
// thinking_token_budget. No single model knows all of them.
function requestBodies(raw, mode = THINK_MODE, budget = THINK_BUDGET) {
  let json;
  try {
    json = JSON.parse(raw);
  } catch {
    return [{ label: "original", body: raw }];
  }
  const ct = { ...(json.chat_template_kwargs || {}) };
  const withFields = (fields) => JSON.stringify({ ...json, ...fields });
  const list = [];

  if (mode === "full") return [{ label: "original", body: raw }];

  if (mode === "off") {
    list.push({ label: "sem pensar", body: withFields({ chat_template_kwargs: { ...ct, enable_thinking: false } }) });
  } else {
    const short = { chat_template_kwargs: { ...ct, enable_thinking: true, low_effort: true }, reasoning_effort: "low" };
    if (Number.isFinite(budget) && budget > 0) {
      list.push({ label: "pensar pouco + limite", body: withFields({ ...short, thinking_token_budget: budget }) });
    }
    list.push({ label: "pensar pouco", body: withFields(short) });
    list.push({ label: "low_effort", body: withFields({ chat_template_kwargs: { ...ct, enable_thinking: true, low_effort: true } }) });
    list.push({ label: "reasoning_effort low", body: withFields({ reasoning_effort: "low" }) });
  }

  list.push({ label: "original", body: raw });
  return list;
}

// One HTTP/1.1 request to NVIDIA. Resolves with the response stream.
function upstream(path, method, body, key, timeoutMs = IDLE_TIMEOUT_MS) {
  return new Promise((resolve, reject) => {
    const options = {
      hostname: UPSTREAM_URL.hostname,
      path,
      method,
      headers: {
        Accept: "text/event-stream, application/json",
        "Accept-Encoding": "identity",
        "User-Agent": "nemotron-janitor-proxy/1.1",
      },
    };
    if (key) options.headers.Authorization = `Bearer ${key}`;
    if (body) {
      options.headers["Content-Type"] = "application/json";
      options.headers["Content-Length"] = Buffer.byteLength(body);
    }

    if (UPSTREAM_URL.port) options.port = UPSTREAM_URL.port;
    const req = transport.request(options, resolve);
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`idle timeout after ${timeoutMs / 1000} s`)));
    req.on("error", reject);
    if (body) req.write(body);
    req.end();
  });
}

// Pede uma resposta curta a um modelo. Devolve o estado e o tempo ate ao 1.o pedaco.
async function testModelOnce(model, key) {
  const t0 = Date.now();
  try {
    const payload = { model, messages: [{ role: "user", content: "hi" }], max_tokens: 8, stream: true };
    const up = await upstream("/v1/chat/completions", "POST", JSON.stringify(payload), key);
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
    // Open /test?model=z-ai/glm-5.3-flash in the browser.
    const key = process.env.NVIDIA_API_KEY;
    if (!key) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "NVIDIA_API_KEY is not set in Render" }));
      return;
    }
    const q = new URL(req.url, "http://x").searchParams;
    const model = q.get("model") || "z-ai/glm-5.3-flash";
    const useStream = q.get("stream") === "1";
    const noThink = q.get("think") ? q.get("think").toLowerCase() : THINK_MODE;
    const budget = q.get("budget") ? Number(q.get("budget")) : THINK_BUDGET;
    const started = Date.now();
    try {
      const payload = {
        model,
        messages: [{ role: "user", content: "Say hi in 3 words." }],
        max_tokens: 16,
      };
      if (useStream) payload.stream = true;
      const first = requestBodies(JSON.stringify(payload), noThink, budget)[0];
      const up = await upstream("/v1/chat/completions", "POST", first.body, key);
      const parts = [];
      let firstChunkMs = null;
      for await (const chunk of up) {
        if (firstChunkMs === null) firstChunkMs = Date.now() - started;
        parts.push(chunk);
      }
      const text = Buffer.concat(parts).toString("utf8");
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ model, stream: useStream, think: noThink, budget, mode: first.label, status: up.statusCode, ms: Date.now() - started, firstChunkMs, body: text.slice(0, 400) }));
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
    // Shows which models answer from this server and how long they take to start.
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
      "minimaxai/minimax-m3.1-flash",
      "qwen/qwen4-35b-a3b",
      "stepfun-ai/step-5-preview",
    ];
    const started = Date.now();
    const results = await Promise.all(
      list.map(async (model) => {
        const t0 = Date.now();
        try {
          const payload = { model, messages: [{ role: "user", content: "hi" }], max_tokens: 8, stream: true };
          const up = await upstream("/v1/chat/completions", "POST", JSON.stringify(payload), key);
          let firstChunkMs = null;
          for await (const _chunk of up) {
            if (firstChunkMs === null) firstChunkMs = Date.now() - t0;
            if (firstChunkMs !== null) break; // first data is enough
          }
          up.destroy();
          return { model, status: up.statusCode, firstChunkMs, ms: Date.now() - t0 };
        } catch (err) {
          return { model, ms: Date.now() - t0, cause: causeOf(err) };
        }
      })
    );
    res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ ms: Date.now() - started, results }, null, 2));
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/debug")) {
    // Tries to reach NVIDIA from this server, to show why a request fails.
    try {
      const up = await upstream("/v1/models", "GET", null, null);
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
    res.end(JSON.stringify({ ok: true, upstream: UPSTREAM }));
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

  // Show how Janitor set the answer. Useful when the reply stops too soon.
  try {
    const j = JSON.parse(body);
    console.log(
      "Pedido:",
      `modelo=${j.model}`,
      `max_tokens=${j.max_tokens ?? "(nao enviado)"}`,
      `temperatura=${j.temperature ?? "(nao enviada)"}`,
      `stream=${j.stream ?? false}`,
      `mensagens=${Array.isArray(j.messages) ? j.messages.length : "?"}`
    );
  } catch {
    // Body is not JSON. Nothing to show.
  }

  // Ask the model to think less, not zero. See THINK_MODE above.
  const candidates = requestBodies(body);

  try {
    let up = null;
    let accepted = 0;
    for (let i = 0; i < candidates.length; i++) {
      const last = i === candidates.length - 1;
      up = await upstream("/v1/chat/completions", "POST", candidates[i].body, key, CHAT_TIMEOUT_MS);
      if (up.statusCode < 400) {
        console.log("Modo usado:", candidates[i].label);
        accepted = i;
        break;
      }
      // Only a refused field is worth a second try. Other errors go straight back.
      if (![400, 404, 422].includes(up.statusCode)) break;
      const parts = [];
      for await (const chunk of up) parts.push(chunk);
      console.log("Recusado:", candidates[i].label, up.statusCode, Buffer.concat(parts).toString("utf8").slice(0, 200));
      if (last) {
        res.writeHead(up.statusCode, { ...CORS, "Content-Type": "application/json" });
        res.end(Buffer.concat(parts));
        return;
      }
      up = null;
    }

    const isSSE = /text\/event-stream/i.test(up.headers["content-type"] || "");
    const headers = { ...CORS, "Content-Type": up.headers["content-type"] || "application/json" };
    res.writeHead(up.statusCode || 502, headers);
    if (!isSSE) {
      pipeWithWatchdog(up, res);
      return;
    }
    let base = null;
    try {
      base = JSON.parse(candidates[accepted].body);
    } catch {
      base = null;
    }
    await relayReply(up, res, {
      json: base,
      plainBody: withoutBudget(candidates[accepted].body),
      key,
    });
  } catch (err) {
    console.error("Upstream failed:", causeOf(err));
    res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Upstream failed", detail: causeOf(err) }));
  }
});

// How many times the relay asks the model to continue after a stall.
// MAX_CONTINUE = 0 turns the continuation off.
const MAX_CONTINUE = Number(process.env.MAX_CONTINUE ?? 2);

// Sometimes the model does not stop: it writes word after word with no
// sentences (a broken loop) and keeps going. That is not an answer, and the
// chat fills with noise. So the relay has a size limit and a check for junk.
// MAX_REPLY_CHARS = biggest answer, in letters. 0 = no limit.
const MAX_REPLY_CHARS = Number(process.env.MAX_REPLY_CHARS ?? 8000);

// Biggest continuation, in tokens. 0 = same limit as the first request.
const CONTINUE_TOKENS = Number(process.env.CONTINUE_TOKENS ?? 1024);

// True when the end of the text is a broken loop, not normal writing.
// Signs: one "word" with 32 or more letters, words that are too long on
// average, or almost no spaces. Normal prose has words of about 5 letters.
function looksBroken(text) {
  const tail = text.slice(-2000);
  if (!tail) return false;
  if (/(^|\s)\S{32,}/.test(tail)) return true;
  const spaces = (tail.match(/\s/g) || []).length;
  if (tail.length > 400 && spaces / tail.length < 0.03) return true;
  const words = tail.split(/\s+/).filter((w) => w.length > 0).slice(-60);
  if (words.length >= 20) {
    const avg = words.reduce((sum, w) => sum + w.length, 0) / words.length;
    if (avg > 12) return true;
  }
  return false;
}

// Reads the answer text out of the streamed pieces, so the relay knows what
// the model already wrote when the stream goes quiet.
function sseTextPicker() {
  let buf = "";
  return (chunk) => {
    buf += chunk.toString("utf8");
    let out = "";
    let idx;
    while ((idx = buf.indexOf("\n")) !== -1) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      try {
        const json = JSON.parse(data);
        const delta = json.choices && json.choices[0] && json.choices[0].delta;
        // Only the answer counts. The thinking notes are not the answer.
        if (delta && typeof delta.content === "string") out += delta.content;
      } catch {
        // Piece of JSON split across two chunks. The next chunk completes it.
      }
    }
    return out;
  };
}

// Sends one answer from NVIDIA to the browser. Resolves when that answer ends.
// stalled = true means NVIDIA stopped sending data for IDLE_STREAM_MS.
function pump(up, res, isClientGone) {
  const isSSE = /text\/event-stream/i.test(up.headers["content-type"] || "");
  const pick = sseTextPicker();
  return new Promise((resolve) => {
    let text = "";
    let done = false;
    let idle = null;
    const finish = (stalled, long = false) => {
      if (done) return;
      done = true;
      clearTimeout(idle);
      if (stalled || long) up.destroy();
      resolve({ text, stalled, isSSE, long });
    };
    const arm = () => {
      clearTimeout(idle);
      if (isSSE && IDLE_STREAM_MS > 0) idle = setTimeout(() => finish(true), IDLE_STREAM_MS);
    };
    up.on("data", (chunk) => {
      if (isClientGone()) return finish(false);
      try {
        res.write(chunk);
      } catch {
        return finish(false);
      }
      text += pick(chunk);
      if (MAX_REPLY_CHARS > 0 && text.length > MAX_REPLY_CHARS) return finish(false, true);
      arm();
    });
    up.on("end", () => finish(false));
    up.on("close", () => finish(false));
    up.on("error", (err) => {
      console.error("Stream failed:", causeOf(err));
      finish(false);
    });
    arm();
  });
}

// Ends the reply in a clean way, so Janitor stops loading and keeps the text.
function endReply(res) {
  try {
    res.write(`data: {"id":"relay","object":"chat.completion.chunk","created":${Math.floor(Date.now() / 1000)},"model":"relay","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`);
  } catch {
    // The browser is already gone.
  }
  try {
    res.end();
  } catch {
    // Already closed.
  }
}

// Sends a reply and, if NVIDIA goes quiet in the middle, asks the model to
// continue from the last word. The user gets the full answer, not 2 lines.
async function relayReply(up, res, ctx) {
  let text = "";
  let current = up;
  let retriedEmpty = false;
  const isClientGone = () => res.writableEnded || res.destroyed;

  for (let round = 0; round <= MAX_CONTINUE; round++) {
    const result = await pump(current, res, isClientGone);
    text += result.text;
    if (isClientGone()) return;
    if (result.long) {
      console.log(`Resposta sem fim util (mais de ${MAX_REPLY_CHARS} letras). Fechada.`);
      endReply(res);
      return;
    }
    if (!result.stalled) {
      endReply(res);
      return;
    }
    console.log(`NVIDIA calou-se. Ja tinha ${text.length} letras.`);
    // Do not ask for more of a broken loop. It would only add noise.
    if (looksBroken(text)) {
      console.log("O fim da resposta parece lixo (palavras soltas). Sem continuacao.");
      endReply(res);
      return;
    }
    if (MAX_CONTINUE <= 0 || round === MAX_CONTINUE) {
      endReply(res);
      return;
    }
    // Nothing arrived yet: try the same request again, without the thinking ceiling.
    const empty = text.trim().length === 0;
    if (empty && retriedEmpty) {
      endReply(res);
      return;
    }
    const body = empty ? ctx.plainBody : continuationBody(ctx.json, text);
    if (!body) {
      endReply(res);
      return;
    }
    if (empty) retriedEmpty = true;
    try {
      const next = await upstream("/v1/chat/completions", "POST", body, ctx.key, CHAT_TIMEOUT_MS);
      if (next.statusCode >= 400) {
        const parts = [];
        for await (const chunk of next) parts.push(chunk);
        console.log("Continuacao recusada:", next.statusCode, Buffer.concat(parts).toString("utf8").slice(0, 160));
        endReply(res);
        return;
      }
      console.log(empty ? "Repetir o pedido (sem tecto)." : "A pedir a continuacao.");
      current = next;
    } catch (err) {
      console.error("Continuacao falhou:", causeOf(err));
      endReply(res);
      return;
    }
  }
  endReply(res);
}

// The same request without the thinking ceiling, which may be what stopped the text.
function withoutBudget(raw) {
  try {
    const json = JSON.parse(raw);
    delete json.thinking_token_budget;
    delete json.reasoning_budget;
    return requestBodies(JSON.stringify(json), THINK_MODE, 0)[0].body;
  } catch {
    return raw;
  }
}

// The request that asks the model to carry on after the last word.
function continuationBody(base, partial) {
  if (!base || !Array.isArray(base.messages)) return null;
  const { thinking_token_budget, reasoning_budget, ...base2 } = base;
  const json = {
    ...base2,
    stream: true,
    // A continuation must end too. Without a size limit the model can loop.
    max_tokens: CONTINUE_TOKENS > 0 ? CONTINUE_TOKENS : base2.max_tokens,
    messages: [
      ...base.messages,
      { role: "assistant", content: partial },
      {
        role: "user",
        content:
          "Continua a tua ultima mensagem exactamente a partir da ultima palavra, " +
          "no mesmo papel e no mesmo estilo. " +
          "Nao repitas o que ja escreveste. Nao escrevas nada sobre este pedido.",
      },
    ],
  };
  // No thinking ceiling here: it may be the reason the answer stopped.
  return withoutBudget(JSON.stringify(json));
}

// Old single-answer pass-through, kept for the non-streamed case.
function pipeWithWatchdog(up, res) {
  const isSSE = /text\/event-stream/i.test(up.headers["content-type"] || "");
  const started = Date.now();
  let bytes = 0;
  let done = false;
  let idle = null;

  const stop = () => {
    clearTimeout(idle);
    idle = null;
  };

  const finish = (why) => {
    if (done) return;
    done = true;
    stop();
    console.log("Fim da resposta:", why, `${bytes} bytes em ${Date.now() - started} ms`);
    if (isSSE) {
      // A proper ending, so Janitor stops the loading dots and keeps the text.
      try {
        res.write(`data: {"id":"relay","object":"chat.completion.chunk","created":${Math.floor(Date.now() / 1000)},"model":"relay","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`);
      } catch {
        // The browser is already gone.
      }
    }
    try {
      res.end();
    } catch {
      // Already closed.
    }
    up.destroy();
  };

  const arm = () => {
    stop();
    if (!isSSE || !(IDLE_STREAM_MS > 0)) return;
    idle = setTimeout(() => finish(`NVIDIA calou-se ${IDLE_STREAM_MS / 1000} s`), IDLE_STREAM_MS);
  };

  up.on("data", (chunk) => {
    bytes += chunk.length;
    arm();
  });
  up.on("end", () => finish("fim normal"));
  up.on("close", () => finish("ligacao fechada"));
  up.on("error", (err) => {
    console.error("Stream failed:", causeOf(err));
    finish("erro");
  });
  res.on("close", () => {
    if (done) return;
    done = true;
    stop();
    up.destroy();
  });

  arm();
  up.pipe(res, { end: false });
}

// The real reason of a failed call is in err.cause, not in err.message.
function causeOf(err) {
  const c = (err && err.cause) || err;
  if (!c) return "unknown error";
  const parts = [c.code, c.message].filter(Boolean);
  for (const e of c.errors || []) parts.push(e.code || e.message);
  return parts.join(" ") || String(c);
}

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Relay on port ${PORT} -> ${UPSTREAM}`);
});
