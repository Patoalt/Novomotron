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

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

// One HTTP/1.1 request to NVIDIA. Resolves with the response stream.
function upstream(path, method, body, key) {
  return new Promise((resolve, reject) => {
    const options = {
      hostname: UPSTREAM_URL.hostname,
      path,
      method,
      headers: {
        Accept: "text/event-stream, application/json",
        "Accept-Encoding": "identity",
      },
    };
    if (key) options.headers.Authorization = `Bearer ${key}`;
    if (body) {
      options.headers["Content-Type"] = "application/json";
      options.headers["Content-Length"] = Buffer.byteLength(body);
    }

    const req = https.request(options, resolve);
    req.setTimeout(IDLE_TIMEOUT_MS, () => req.destroy(new Error(`idle timeout after ${IDLE_TIMEOUT_MS / 1000} s`)));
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

  try {
    const up = await upstream("/v1/chat/completions", "POST", body, key);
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
