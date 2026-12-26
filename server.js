import http from "node:http";
import dns from "node:dns";

// Some hosts (cloud containers) have a broken IPv6 route. Try IPv4 first.
dns.setDefaultResultOrder("ipv4first");

const PORT = process.env.PORT || 3000;
const BASE = "https://integrate.api.nvidia.com/v1";
const UPSTREAM = `${BASE}/chat/completions`;

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Requested-With",
  "Access-Control-Max-Age": "86400",
};

const server = http.createServer(async (req, res) => {
  if (req.method === "OPTIONS") {
    res.writeHead(204, CORS);
    res.end();
    return;
  }

  if (req.method === "GET" && req.url.startsWith("/debug")) {
    // Tries to reach NVIDIA from this server, to show why a request fails.
    try {
      const r = await fetch(`${BASE}/models`);
      res.writeHead(200, { ...CORS, "Content-Type": "application/json" });
      res.end(JSON.stringify({ reachable: true, status: r.status, upstream: UPSTREAM }));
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
    const upstream = await fetchWithRetry(UPSTREAM, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
        Authorization: `Bearer ${key}`,
      },
      body,
    });

    const headers = { ...CORS, "Content-Type": upstream.headers.get("content-type") || "application/json" };
    res.writeHead(upstream.status, headers);

    if (!upstream.body) {
      res.end();
      return;
    }
    for await (const chunk of upstream.body) res.write(chunk);
    res.end();
  } catch (err) {
    console.error("Upstream failed:", causeOf(err));
    res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Upstream failed", detail: causeOf(err) }));
  }
});

// The real reason of a failed fetch is in err.cause, not in err.message.
function causeOf(err) {
  const c = err && err.cause;
  if (!c) return String(err);
  const parts = [c.code, c.message].filter(Boolean);
  for (const e of c.errors || []) parts.push(e.code || e.message);
  return parts.join(" ") || String(c);
}

// Retry once on a connection failure (cold start, DNS, dropped socket).
async function fetchWithRetry(url, options) {
  try {
    return await fetch(url, options);
  } catch (err) {
    const code = (err.cause && err.cause.code) || "";
    const temporary = ["UND_ERR_CONNECT_TIMEOUT", "ECONNRESET", "UND_ERR_SOCKET", "EAI_AGAIN", "ETIMEDOUT"].includes(code);
    if (!temporary) throw err;
    await new Promise((r) => setTimeout(r, 800));
    return await fetch(url, options);
  }
}

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Relay on port ${PORT} -> ${UPSTREAM}`);
});
