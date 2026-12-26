// A serverless stand-in for server/index.js, used by the static demo.
//
// Each tab runs one hub. Room state lives in localStorage (so a board
// survives reloads) and every change is relayed to the other tabs of this
// browser over a BroadcastChannel. The protocol and the merge rule (higher
// element version wins, lower versionNonce breaks ties) are the same as the
// Socket.IO server's, so Collab can't tell the difference.

type Handler = (data: any) => void;
type Room = { elements: Record<string, any>; files: Record<string, any> };
type Msg = { type: string; from: string; data: any };

const shouldAccept = (existing: any, incoming: any) =>
  !existing ||
  (incoming.version !== existing.version ? incoming.version > existing.version : incoming.versionNonce < existing.versionNonce);

const byIndex = (a: any, b: any) => ((a.index ?? "") < (b.index ?? "") ? -1 : (a.index ?? "") > (b.index ?? "") ? 1 : 0);

export class LocalHub {
  readonly id = Math.random().toString(36).slice(2, 12);
  connected = true;
  private handlers = new Map<string, Handler[]>();
  private channel: BroadcastChannel | null = null;
  private roomId = "";
  private room: Room = { elements: {}, files: {} };
  private profile: any = null;
  private saveTimer: number | undefined;
  private onUnload = () => this.post("user-left", { id: this.id });

  constructor() {
    setTimeout(() => this.deliver("connect", undefined), 0);
    window.addEventListener("beforeunload", this.onUnload);
  }

  on(event: string, cb: Handler) {
    this.handlers.set(event, [...(this.handlers.get(event) ?? []), cb]);
    return this;
  }

  private deliver(event: string, data: any) {
    for (const cb of this.handlers.get(event) ?? []) cb(data);
  }

  private post(type: string, data: any) {
    this.channel?.postMessage({ type, from: this.id, data } satisfies Msg);
  }

  private storageKey() {
    return `mathlab-room-${this.roomId}`;
  }

  private save() {
    clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => {
      try {
        localStorage.setItem(this.storageKey(), JSON.stringify(this.room));
      } catch (e) {
        console.warn("could not persist board (storage full?)", e);
      }
    }, 300);
  }

  private merge(elements: any[]) {
    const accepted = [];
    for (const el of elements ?? []) {
      if (el && typeof el.id === "string" && shouldAccept(this.room.elements[el.id], el)) {
        this.room.elements[el.id] = el;
        accepted.push(el);
      }
    }
    if (accepted.length) this.save();
    return accepted;
  }

  private addFiles(files: any[]) {
    const fresh = (files ?? []).filter((f) => f && !this.room.files[f.id]);
    for (const f of fresh) this.room.files[f.id] = f;
    if (fresh.length) this.save();
    return fresh;
  }

  emit(event: string, data: any = {}) {
    switch (event) {
      case "join-room": {
        this.roomId = data.roomId;
        try {
          this.room = JSON.parse(localStorage.getItem(this.storageKey()) || "null") ?? { elements: {}, files: {} };
        } catch {
          this.room = { elements: {}, files: {} };
        }
        this.profile = { id: this.id, name: data.user?.name ?? "Guest", color: data.user?.color ?? "#4f46e5" };
        this.channel = new BroadcastChannel(`mathlab-${this.roomId}`);
        this.channel.onmessage = (e: MessageEvent<Msg>) => this.receive(e.data);
        this.deliver("init-room", {
          elements: Object.values(this.room.elements).sort(byIndex),
          files: Object.values(this.room.files),
          users: [],
        });
        this.post("user-joined", this.profile);
        break;
      }
      case "scene-update": {
        const accepted = this.merge(data.elements);
        if (accepted.length) this.post("scene-update", { elements: accepted });
        break;
      }
      case "files": {
        const fresh = this.addFiles(data.files);
        if (fresh.length) this.post("files", { files: fresh });
        break;
      }
      case "pointer":
        this.post("pointer", { ...data, id: this.id });
        break;
      case "user-update":
        this.profile = { ...this.profile, ...data };
        this.post("user-joined", this.profile);
        break;
    }
  }

  private receive(msg: Msg) {
    if (!msg || msg.from === this.id) return;
    switch (msg.type) {
      case "scene-update": {
        const accepted = this.merge(msg.data.elements);
        if (accepted.length) this.deliver("scene-update", { elements: accepted });
        break;
      }
      case "files": {
        const fresh = this.addFiles(msg.data.files);
        if (fresh.length) this.deliver("files", { files: fresh });
        break;
      }
      case "user-joined":
        this.deliver("user-joined", msg.data);
        // Introduce ourselves to the newcomer.
        this.post("user-present", this.profile);
        break;
      case "user-present":
        this.deliver("user-joined", msg.data);
        break;
      default:
        this.deliver(msg.type, msg.data);
    }
  }

  close() {
    this.onUnload();
    window.removeEventListener("beforeunload", this.onUnload);
    this.channel?.close();
    this.connected = false;
  }
}
