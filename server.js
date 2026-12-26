// Small relay: Janitor AI (browser) -> this server -> NVIDIA NIM API.
import http from "node:http";
import https from "node:https";
import dns from "node:dns";

dns.setDefaultResultOrder("ipv4first");

const PORT = process.env.PORT || 3000;
const BASE = "https://integrate.api.nvidia.com/v1";
const UPSTREAM = `${BASE}/chat/completions`;
const UPSTREAM_URL = new URL(UPSTREAM);
const IDLE_TIMEOUT_MS = 60000;
const CHAT_TIMEOUT_MS = 240000;

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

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

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, CORS);
    res.end();
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/test")) {
    // Small chat request, made by the server itself, to test the NVIDIA key and a model.
    const key = process.env.NVIDIA_API_KEY;
    if (!key) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "NVIDIA_API_KEY is not set in Render" }));
      return;
    }
    const q = new URL(req.url, "http://x").searchParams;
    const model = q.get("model") || "z-ai/glm-5.3-flash";
    const useStream = q.get("stream") === "1";
    const started = Date.now();
    try {
      const payload = {
        model,
        messages: [{ role: "user", content: "Say hi in 3 words." }],
        max_tokens: 16,
      };
      if (useStream) payload.stream = true;
      const up = await upstream("/v1/chat/completions", "POST", JSON.stringify(payload), key);
      const parts = [];
      let firstChunkMs = null;
      for await (const chunk of up) {
        if (firstChunkMs === null) firstChunkMs = Date.now() - started;
        parts.push(chunk);
      }
      const text = Buffer.concat(parts).toString("utf8");
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ model, stream: useStream, status: up.statusCode, ms: Date.now() - started, firstChunkMs, body: text.slice(0, 400) }));
    } catch (err) {
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ model, ms: Date.now() - started, cause: causeOf(err) }));
    }
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/debug")) {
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

  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  let body = Buffer.concat(chunks).toString("utf8");

  const serverKey = process.env.NVIDIA_API_KEY;
  const clientKey = (req.headers["authorization"] || "").replace(/^Bearer\s+/i, "").trim();
  const key = serverKey || clientKey;

  if (!key) {
    res.writeHead(401, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "No NVIDIA API key" }));
    return;
  }

  if (process.env.NVIDIA_MODEL) {
    try {
      const json = JSON.parse(body);
      json.model = process.env.NVIDIA_MODEL;
      body = JSON.stringify(json);
    } catch {
      // Body is not JSON; send it unchanged.
    }
  }

  try {
    const up = await upstream("/v1/chat/completions", "POST", body, key, CHAT_TIMEOUT_MS);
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
