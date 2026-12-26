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
const BASE = "https://integrate.api.nvidia.com/v1";
const UPSTREAM = `${BASE}/chat/completions`;
const UPSTREAM_URL = new URL(UPSTREAM);
const IDLE_TIMEOUT_MS = 60000; // no data for 60 s = give up
const CHAT_TIMEOUT_MS = 240000; // a slow model may take a while to start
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

    const req = https.request(options, resolve);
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

  // Ask the model to think less, not zero. See THINK_MODE above.
  const candidates = requestBodies(body);

  try {
    let up = null;
    for (let i = 0; i < candidates.length; i++) {
      const last = i === candidates.length - 1;
      up = await upstream("/v1/chat/completions", "POST", candidates[i].body, key, CHAT_TIMEOUT_MS);
      if (up.statusCode < 400) {
        console.log("Modo usado:", candidates[i].label);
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

    const headers = { ...CORS, "Content-Type": up.headers["content-type"] || "application/json" };
    res.writeHead(up.statusCode || 502, headers);
    up.on("error", (err) => {
      console.error("Stream failed:", causeOf(err));
      res.end();
    });
    up.pipe(res);
  } catch (err) {
    console.error("Upstream failed:", causeOf(err));
    res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Upstream failed", detail: causeOf(err) }));
  }
});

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
