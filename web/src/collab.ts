// Real-time collaboration client.
//
// Local changes: every element whose version is newer than what we last sent
// or received is broadcast (batched per animation frame). Remote changes are
// merged with Excalidraw's own `reconcileElements`, so concurrent edits
// converge the same way they do in excalidraw.com's collaboration mode.

import { CaptureUpdateAction, reconcileElements, restoreElements } from "@excalidraw/excalidraw";
import type { ExcalidrawElement } from "@excalidraw/excalidraw/element/types";
import type {
  AppState,
  BinaryFileData,
  BinaryFiles,
  Collaborator,
  ExcalidrawImperativeAPI,
  SocketId,
} from "@excalidraw/excalidraw/types";
import { io } from "socket.io-client";
import { LocalHub } from "./localHub";

export type User = { id?: string; name: string; color: string };

/** The subset of a Socket.IO socket that Collab uses; LocalHub implements it too. */
export interface Transport {
  readonly id: string | undefined;
  readonly connected: boolean;
  on(event: string, cb: (data: any) => void): unknown;
  emit(event: string, data?: any): unknown;
  volatile?: { emit(event: string, data?: any): unknown };
  close(): unknown;
}

/**
 * VITE_COLLAB = "server" (Socket.IO, default) or "local" (tabs of this browser,
 * via BroadcastChannel + localStorage; used for the static GitHub Pages demo).
 */
export const COLLAB_MODE = (import.meta.env.VITE_COLLAB ?? "server") as "server" | "local";

function createTransport(): Transport {
  if (COLLAB_MODE === "local") return new LocalHub();
  return io({ path: "/socket.io", transports: ["websocket", "polling"] }) as unknown as Transport;
}

export class Collab {
  private socket: Transport;
  private versions = new Map<string, number>();
  private sentFiles = new Set<string>();
  private pending = new Map<string, ExcalidrawElement>();
  private flushScheduled = false;
  private collaborators = new Map<SocketId, Collaborator>();
  private users = new Map<string, User>();
  /** Ids of elements that arrived from other users. */
  readonly remoteIds = new Set<string>();
  private lastPointer = 0;

  constructor(
    private api: ExcalidrawImperativeAPI,
    private roomId: string,
    private me: User,
    private onUsersChange: (users: User[], connected: boolean) => void,
  ) {
    this.socket = createTransport();
    this.socket.on("connect", () => {
      this.socket.emit("join-room", { roomId: this.roomId, user: this.me });
      this.emitUsers();
    });
    this.socket.on("disconnect", () => this.emitUsers());
    this.socket.on("init-room", ({ elements, files, users }) => {
      this.addRemoteFiles(files);
      this.applyRemote(elements);
      this.users.clear();
      for (const u of users) if (u.id !== this.socket.id) this.users.set(u.id, u);
      // Anything we drew while disconnected goes up now.
      this.queueChanged(this.api.getSceneElementsIncludingDeleted());
      this.syncFiles(this.api.getFiles());
      this.emitUsers();
    });
    this.socket.on("scene-update", ({ elements }) => this.applyRemote(elements));
    this.socket.on("files", ({ files }) => this.addRemoteFiles(files));
    this.socket.on("user-joined", (u: User) => {
      if (u.id === this.socket.id) return;
      this.users.set(u.id!, u);
      this.emitUsers();
    });
    this.socket.on("user-left", ({ id }) => {
      this.users.delete(id);
      this.collaborators.delete(id);
      this.api.updateScene({ collaborators: new Map(this.collaborators) });
      this.emitUsers();
    });
    this.socket.on("pointer", (p) => {
      const user = this.users.get(p.id);
      this.collaborators.set(p.id, {
        pointer: p.pointer,
        button: p.button,
        selectedElementIds: p.selectedElementIds,
        username: user?.name ?? p.name,
        color: { background: user?.color ?? p.color, stroke: user?.color ?? p.color },
        socketId: p.id,
      });
      this.api.updateScene({ collaborators: new Map(this.collaborators) });
    });
  }

  get connected() {
    return this.socket.connected;
  }

  private emitUsers() {
    this.onUsersChange([...this.users.values()], this.socket.connected);
  }

  private applyRemote(remote: ExcalidrawElement[]) {
    if (!remote?.length) return;
    for (const el of remote) {
      this.versions.set(el.id, el.version);
      this.remoteIds.add(el.id);
    }
    const restored = restoreElements(remote, null);
    const reconciled = reconcileElements(
      this.api.getSceneElementsIncludingDeleted() as any,
      restored as any,
      this.api.getAppState(),
    );
    this.api.updateScene({ elements: reconciled, captureUpdate: CaptureUpdateAction.NEVER });
  }

  private addRemoteFiles(files: BinaryFileData[]) {
    if (!files?.length) return;
    for (const f of files) this.sentFiles.add(f.id);
    this.api.addFiles(files);
  }

  private queueChanged(elements: readonly ExcalidrawElement[]) {
    for (const el of elements) {
      const known = this.versions.get(el.id);
      if (known !== undefined && el.version <= known) continue;
      this.versions.set(el.id, el.version);
      this.pending.set(el.id, el);
    }
    if (this.pending.size && !this.flushScheduled) {
      this.flushScheduled = true;
      requestAnimationFrame(() => {
        this.flushScheduled = false;
        if (!this.socket.connected) return; // re-sent from init-room on reconnect
        const elements = [...this.pending.values()];
        this.pending.clear();
        this.socket.emit("scene-update", { elements });
      });
    }
  }

  private syncFiles(files: BinaryFiles) {
    const fresh = Object.values(files).filter((f) => !this.sentFiles.has(f.id));
    if (!fresh.length || !this.socket.connected) return;
    for (const f of fresh) this.sentFiles.add(f.id);
    this.socket.emit("files", { files: fresh });
  }

  /** Call from Excalidraw's onChange. */
  onLocalChange(elements: readonly ExcalidrawElement[], files: BinaryFiles) {
    this.syncFiles(files);
    this.queueChanged(elements);
  }

  onPointer(pointer: { x: number; y: number; tool: string }, button: string, appState: AppState) {
    const now = performance.now();
    if (now - this.lastPointer < 30) return;
    this.lastPointer = now;
    (this.socket.volatile ?? this.socket).emit("pointer", {
      pointer,
      button,
      selectedElementIds: appState.selectedElementIds,
      name: this.me.name,
      color: this.me.color,
    });
  }

  rename(name: string) {
    this.me = { ...this.me, name };
    this.socket.emit("user-update", { name });
  }

  close() {
    this.socket.close();
  }
}
