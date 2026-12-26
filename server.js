// Relay enxuto: Janitor AI -> este servidor -> NVIDIA NIM API (HTTP/1.1)
import http from "node:http";
import https from "node:https";
import dns from "node:dns";

dns.setDefaultResultOrder("ipv4first");

const PORT = process.env.PORT || 3000;
const BASE = (process.env.NVIDIA_BASE || "https://integrate.api.nvidia.com/v1").replace(/\/+$/, "");
const UPSTREAM = `${BASE}/chat/completions`;
const UPSTREAM_URL = new URL(UPSTREAM);
const transport = UPSTREAM_URL.protocol === "http:" ? http : https;

const CONNECT_TIMEOUT_MS = 180000; // espera até 3 min pela resposta
const IDLE_STREAM_MS = Number(process.env.IDLE_STREAM_MS ?? 90) * 1000; // silêncio máx. entre pedaços

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

function causeOf(err) {
  const c = (err && err.cause) || err;
  if (!c) return "unknown error";
  const parts = [c.code, c.message].filter(Boolean);
  for (const e of c.errors || []) parts.push(e.code || e.message);
  return parts.join(" ") || String(c);
}

function sendJSON(res, status, data) {
  res.writeHead(status, { ...CORS, "Content-Type": "application/json" });
  res.end(JSON.stringify(data));
}

function endSSE(res) {
  try {
    res.write(
      `data: {"id":"relay","object":"chat.completion.chunk","created":${Math.floor(Date.now() / 1000)},"model":"relay","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`
    );
  } catch {}
  try {
    res.end();
  } catch {}
}

function callUpstream(body, key) {
  return new Promise((resolve, reject) => {
    const options = {
      hostname: UPSTREAM_URL.hostname,
      path: UPSTREAM_URL.pathname + UPSTREAM_URL.search,
      method: "POST",
      headers: {
        Accept: "text/event-stream, application/json",
        "Accept-Encoding": "identity",
        "Content-Type": "application/json",
        "Content-Length": Buffer.byteLength(body),
        Authorization: `Bearer ${key}`,
        "User-Agent": "nemotron-janitor-proxy/2.0",
      },
    };
    if (UPSTREAM_URL.port) options.port = UPSTREAM_URL.port;

    const req = transport.request(options, resolve);
    req.setTimeout(CONNECT_TIMEOUT_MS, () =>
      req.destroy(new Error(`timeout após ${CONNECT_TIMEOUT_MS / 1000}s`))
    );
    req.on("error", reject);
    req.write(body);
    req.end();
  });
}

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, CORS);
    res.end();
    return;
  }

  if (req.method === "GET") {
    sendJSON(res, 200, { ok: true, upstream: UPSTREAM });
    return;
  }

  if (req.method !== "POST") {
    sendJSON(res, 405, { error: "Use POST" });
    return;
  }

  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  let body = Buffer.concat(chunks).toString("utf8");

  const serverKey = process.env.NVIDIA_API_KEY;
  const clientKey = (req.headers.authorization || "").replace(/^Bearer\s+/i, "").trim();
  const key = serverKey || clientKey;

  if (!key) {
    sendJSON(res, 401, { error: "No NVIDIA API key" });
    return;
  }

  try {
    const parsed = JSON.parse(body);
    if (process.env.NVIDIA_MODEL) {
      parsed.model = process.env.NVIDIA_MODEL;
      body = JSON.stringify(parsed);
    }
    console.log(
      "Pedido:",
      `modelo=${parsed.model}`,
      `max_tokens=${parsed.max_tokens ?? "(não enviado)"}`,
      `temp=${parsed.temperature ?? "(não enviada)"}`,
      `top_p=${parsed.top_p ?? "(não enviado)"}`,
      `stream=${parsed.stream ?? false}`,
      `msgs=${Array.isArray(parsed.messages) ? parsed.messages.length : "?"}`
    );
  } catch {
    // Se não for JSON válido, repassa como veio.
  }

  let up;
  try {
    up = await callUpstream(body, key);
  } catch (err) {
    console.error("Falha ao conectar na NVIDIA:", causeOf(err));
    sendJSON(res, 502, { error: "Upstream failed", detail: causeOf(err) });
    return;
  }

  const contentType = up.headers["content-type"] || "application/json";
  const isSSE = /text\/event-stream/i.test(contentType);
  const headers = { ...CORS, "Content-Type": contentType };
  if (isSSE) {
    headers["Cache-Control"] = "no-cache";
    headers["X-Accel-Buffering"] = "no";
  }

  res.writeHead(up.statusCode || 502, headers);

  const started = Date.now();
  let bytes = 0;
  let done = false;
  let idleTimer = null;
  let lastTail = "";

  const finish = (reason, timedOut = false) => {
    if (done) return;
    done = true;
    clearTimeout(idleTimer);
    console.log(`Fim: HTTP ${up.statusCode} | ${reason} (${bytes} bytes em ${Date.now() - started} ms)`);
    const match = lastTail.match(/"finish_reason"\s*:\s*"([^"]+)"/);
    if (match) console.log("finish_reason:", match[1]);

    if (isSSE && !res.writableEnded && !res.destroyed && (timedOut || !lastTail.includes("[DONE]"))) {
      endSSE(res);
    } else if (!res.writableEnded) {
      res.end();
    }
    up.destroy();
  };

  const armIdle = () => {
    clearTimeout(idleTimer);
    if (isSSE && IDLE_STREAM_MS > 0) {
      idleTimer = setTimeout(() => finish(`silêncio de ${IDLE_STREAM_MS / 1000}s`, true), IDLE_STREAM_MS);
    }
  };

  up.on("data", (chunk) => {
    bytes += chunk.length;
    lastTail = (lastTail + chunk.toString("utf8")).slice(-500);
    if (!res.writableEnded && !res.destroyed) {
      res.write(chunk);
    }
    armIdle();
  });

  up.on("end", () => finish("normal"));
  up.on("close", () => finish("conexão fechada"));
  up.on("error", (err) => {
    console.error("Erro no stream:", causeOf(err));
    finish("erro");
  });
  res.on("close", () => {
    if (!res.writableEnded) finish("cliente desconectou");
  });
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Relay enxuto na porta ${PORT} -> ${UPSTREAM}`);
});
