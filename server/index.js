// mathLab real-time collaboration server.
//
// - Socket.IO rooms: clients send element deltas; the server keeps the
//   authoritative room state (highest element version wins, same rule as
//   Excalidraw's reconcileElements) and relays deltas to everyone else.
// - Rooms are persisted to server/data/rooms/<room>.json so a board survives
//   restarts and late joiners get the full scene.
// - /api/* is proxied to the Python recognizer (RECOGNIZER_URL).
// - If web/dist exists (npm run build), it is served as the frontend.

import express from "express";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Server } from "socket.io";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3002);
const RECOGNIZER_URL = process.env.RECOGNIZER_URL || "http://127.0.0.1:8000";
const DATA_DIR = process.env.DATA_DIR || path.join(__dirname, "data", "rooms");
const WEB_DIST = path.join(__dirname, "..", "web", "dist");

fs.mkdirSync(DATA_DIR, { recursive: true });

/** @type {Map<string, {elements: Map<string, any>, files: Map<string, any>, users: Map<string, any>, saveTimer?: NodeJS.Timeout}>} */
const rooms = new Map();

const validRoomId = (id) => typeof id === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(id);

function loadRoom(roomId) {
  let room = rooms.get(roomId);
  if (room) return room;
  room = { elements: new Map(), files: new Map(), users: new Map() };
  const file = path.join(DATA_DIR, `${roomId}.json`);
  if (fs.existsSync(file)) {
    try {
      const saved = JSON.parse(fs.readFileSync(file, "utf8"));
      for (const el of saved.elements || []) room.elements.set(el.id, el);
      for (const f of saved.files || []) room.files.set(f.id, f);
    } catch (err) {
      console.error(`could not load room ${roomId}:`, err.message);
    }
  }
  rooms.set(roomId, room);
  return room;
}

function scheduleSave(roomId, room) {
  clearTimeout(room.saveTimer);
  room.saveTimer = setTimeout(() => {
    const data = { elements: [...room.elements.values()], files: [...room.files.values()] };
    fs.writeFile(path.join(DATA_DIR, `${roomId}.json`), JSON.stringify(data), (err) => {
      if (err) console.error(`could not save room ${roomId}:`, err.message);
    });
  }, 1500);
}

// Same precedence as Excalidraw: higher version wins; on a tie the lower
// versionNonce wins, so every peer converges to the same element.
function shouldAccept(existing, incoming) {
  if (!existing) return true;
  if (incoming.version !== existing.version) return incoming.version > existing.version;
  return incoming.versionNonce < existing.versionNonce;
}

const sortedElements = (room) =>
  [...room.elements.values()].sort((a, b) => ((a.index ?? "") < (b.index ?? "") ? -1 : (a.index ?? "") > (b.index ?? "") ? 1 : 0));

const app = express();
app.use(express.json({ limit: "5mb" }));

app.get("/healthz", (_req, res) => res.json({ ok: true, rooms: rooms.size }));

// Proxy recognition calls to the Python service.
app.all("/api/*splat", async (req, res) => {
  try {
    const upstream = await fetch(RECOGNIZER_URL + req.originalUrl, {
      method: req.method,
      headers: { "content-type": "application/json" },
      body: ["GET", "HEAD"].includes(req.method) ? undefined : JSON.stringify(req.body),
    });
    res.status(upstream.status).type(upstream.headers.get("content-type") || "application/json");
    res.send(Buffer.from(await upstream.arrayBuffer()));
  } catch (err) {
    res.status(502).json({ error: `recognizer unavailable at ${RECOGNIZER_URL}: ${err.message}` });
  }
});

if (fs.existsSync(WEB_DIST)) {
  app.use(express.static(WEB_DIST));
  app.get(/^(?!\/socket\.io|\/api).*/, (_req, res) => res.sendFile(path.join(WEB_DIST, "index.html")));
}

const server = http.createServer(app);
const io = new Server(server, { maxHttpBufferSize: 25e6, cors: { origin: true } });

io.on("connection", (socket) => {
  let roomId = null;

  socket.on("join-room", ({ roomId: requested, user } = {}) => {
    if (!validRoomId(requested)) return socket.emit("error-message", "invalid room id");
    roomId = requested;
    const room = loadRoom(roomId);
    socket.join(roomId);
    const profile = {
      id: socket.id,
      name: String(user?.name || "Guest").slice(0, 40),
      color: String(user?.color || "#4f46e5").slice(0, 16),
    };
    room.users.set(socket.id, profile);
    socket.emit("init-room", {
      elements: sortedElements(room),
      files: [...room.files.values()],
      users: [...room.users.values()],
    });
    socket.to(roomId).emit("user-joined", profile);
  });

  socket.on("scene-update", ({ elements } = {}) => {
    if (!roomId || !Array.isArray(elements)) return;
    const room = loadRoom(roomId);
    const accepted = [];
    for (const el of elements) {
      if (!el || typeof el.id !== "string" || typeof el.version !== "number") continue;
      if (shouldAccept(room.elements.get(el.id), el)) {
        room.elements.set(el.id, el);
        accepted.push(el);
      }
    }
    if (accepted.length) {
      socket.to(roomId).emit("scene-update", { elements: accepted });
      scheduleSave(roomId, room);
    }
  });

  socket.on("files", ({ files } = {}) => {
    if (!roomId || !Array.isArray(files)) return;
    const room = loadRoom(roomId);
    const fresh = files.filter((f) => f && typeof f.id === "string" && !room.files.has(f.id));
    for (const f of fresh) room.files.set(f.id, f);
    if (fresh.length) {
      socket.to(roomId).emit("files", { files: fresh });
      scheduleSave(roomId, room);
    }
  });

  // Volatile: cursors are high-frequency and losing one is harmless.
  socket.on("pointer", (payload = {}) => {
    if (!roomId) return;
    socket.volatile.to(roomId).emit("pointer", { ...payload, id: socket.id });
  });

  socket.on("user-update", (user = {}) => {
    if (!roomId) return;
    const room = loadRoom(roomId);
    const profile = room.users.get(socket.id);
    if (!profile) return;
    if (user.name) profile.name = String(user.name).slice(0, 40);
    if (user.color) profile.color = String(user.color).slice(0, 16);
    io.to(roomId).emit("user-joined", profile);
  });

  socket.on("disconnect", () => {
    if (!roomId) return;
    const room = rooms.get(roomId);
    room?.users.delete(socket.id);
    socket.to(roomId).emit("user-left", { id: socket.id });
  });
});

server.listen(PORT, () => {
  console.log(`mathLab collab server on http://localhost:${PORT} (recognizer: ${RECOGNIZER_URL})`);
});
