// Small relay: Janitor AI (browser) -> this server -> NVIDIA NIM API.
// NVIDIA sends no CORS headers, so the browser cannot call it directly.
// This server adds the CORS headers and passes the request through, including streamed replies.

import http from "node:http";

const PORT = process.env.PORT || 3000;
const UPSTREAM = "https://integrate.api.nvidia.com/v1/chat/completions";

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
    const upstream = await fetch(UPSTREAM, {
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
    res.writeHead(502, { ...CORS, "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Upstream failed", detail: String(err) }));
  }
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Relay on port ${PORT} -> ${UPSTREAM}`);
});
