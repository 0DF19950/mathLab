import {
  CaptureUpdateAction,
  convertToExcalidrawElements,
  Excalidraw,
  MainMenu,
  newElementWith,
  sceneCoordsToViewportCoords,
} from "@excalidraw/excalidraw";
import type {
  ExcalidrawElement,
  ExcalidrawFreeDrawElement,
  FileId,
} from "@excalidraw/excalidraw/element/types";
import type { AppState, BinaryFiles, ExcalidrawImperativeAPI } from "@excalidraw/excalidraw/types";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Collab, COLLAB_MODE, type User } from "./collab";
import { boxOf, clusterAround, isFreeDraw, toStroke, type Box } from "./ink";
import { MathCard, type Recognition } from "./MathCard";
import { renderLatexToSvg } from "./mathRender";
import { createRecognizer, type RecInfo, type Recognizer } from "./recognition";

// One recognizer for the app; picks the server or the in-browser model.
const recognizerPromise: Promise<Recognizer> = createRecognizer();

const COLORS = ["#e03131", "#2f9e44", "#1971c2", "#f08c00", "#9c36b5", "#0c8599", "#e8590c", "#5f3dc4"];
const randomId = (n = 10) =>
  Array.from(crypto.getRandomValues(new Uint8Array(n)), (b) => "abcdefghijkmnpqrstuvwxyz23456789"[b % 32]).join("");

function getRoomId(): string {
  const m = /room=([A-Za-z0-9_-]{1,64})/.exec(location.hash);
  if (m) return m[1];
  const id = randomId();
  history.replaceState(null, "", `#room=${id}`);
  return id;
}

function getMe(): User {
  const saved = localStorage.getItem("mathlab-user");
  if (saved) return JSON.parse(saved);
  const me = { name: `Guest ${Math.floor(Math.random() * 900 + 100)}`, color: COLORS[Math.floor(Math.random() * COLORS.length)] };
  localStorage.setItem("mathlab-user", JSON.stringify(me));
  return me;
}

type Health = RecInfo | null;

export default function App() {
  const [api, setApi] = useState<ExcalidrawImperativeAPI | null>(null);
  const roomId = useMemo(getRoomId, []);
  const [me, setMe] = useState<User>(getMe);
  const [users, setUsers] = useState<User[]>([]);
  const [connected, setConnected] = useState(false);
  const [autoRecognize, setAutoRecognize] = useState(() => localStorage.getItem("mathlab-auto") !== "off");
  const [rec, setRec] = useState<Recognition | null>(null);
  const [health, setHealth] = useState<Health>(null);
  const [view, setView] = useState({ scrollX: 0, scrollY: 0, zoom: 1, w: 0, h: 0 });
  const [selectedInk, setSelectedInk] = useState<ExcalidrawFreeDrawElement[]>([]);
  const [selectedMath, setSelectedMath] = useState<ExcalidrawElement | null>(null);

  const collabRef = useRef<Collab | null>(null);
  const inkSignature = useRef("");
  const dismissed = useRef(new Set<string>());
  const recTimer = useRef<number | undefined>(undefined);
  const reqSeq = useRef(0);
  const autoRecognizeRef = useRef(autoRecognize);
  const [copied, setCopied] = useState(false);

  // --- collaboration ------------------------------------------------------
  useEffect(() => {
    if (!api) return;
    const collab = new Collab(api, roomId, me, (u, c) => {
      setUsers(u);
      setConnected(c);
    });
    collabRef.current = collab;
    return () => collab.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, roomId]);

  // --- recognizer health --------------------------------------------------
  useEffect(() => {
    const poll = () =>
      recognizerPromise
        .then((r) => r.info())
        .then(setHealth)
        .catch((e) => setHealth({ ok: false, backend: "server", error: String(e?.message ?? e) }));
    poll();
    const t = setInterval(poll, 30000);
    return () => clearInterval(t);
  }, []);

  // --- recognition --------------------------------------------------------
  const recognize = useCallback(
    async (strokes: ExcalidrawFreeDrawElement[], source: "auto" | "selection") => {
      if (!strokes.length) return;
      const seq = ++reqSeq.current;
      const box = boxOf(strokes);
      const ids = strokes.map((s) => s.id);
      setRec({ status: "loading", ids, box, latex: "", source });
      try {
        const recognizer = await recognizerPromise;
        const data = await recognizer.recognize(strokes.map(toStroke));
        if (seq !== reqSeq.current) return;
        setRec({ status: "ok", ids, box, latex: data.latex, confidence: data.confidence, ms: data.ms, source });
      } catch (err: any) {
        if (seq !== reqSeq.current) return;
        setRec({ status: "error", ids, box, latex: "", error: err.message, source });
      }
    },
    [],
  );

  const pendingLocalInk = useCallback(
    (elements: readonly ExcalidrawElement[]) =>
      elements.filter(
        (el): el is ExcalidrawFreeDrawElement =>
          isFreeDraw(el) && !collabRef.current?.remoteIds.has(el.id) && !dismissed.current.has(el.id),
      ),
    [],
  );

  const onChange = useCallback(
    (elements: readonly ExcalidrawElement[], appState: AppState, files: BinaryFiles) => {
      collabRef.current?.onLocalChange(elements, files);

      const z = appState.zoom.value;
      setView((v) =>
        v.scrollX === appState.scrollX && v.scrollY === appState.scrollY && v.zoom === z &&
        v.w === appState.width && v.h === appState.height
          ? v
          : { scrollX: appState.scrollX, scrollY: appState.scrollY, zoom: z, w: appState.width, h: appState.height },
      );

      // Selection-driven modes.
      const selected = elements.filter((e) => appState.selectedElementIds[e.id] && !e.isDeleted);
      const ink = selected.filter(isFreeDraw);
      setSelectedInk((prev) => (prev.length === ink.length && prev.every((p, i) => p === ink[i]) ? prev : ink));
      const math = selected.length === 1 && selected[0].type === "image" && selected[0].customData?.latex ? selected[0] : null;
      setSelectedMath((prev) => (prev?.id === math?.id && prev?.version === math?.version ? prev : math));

      // Auto-recognize: when the set of finished local strokes changes.
      if (appState.newElement) return; // still drawing
      const pending = pendingLocalInk(elements);
      const sig = pending.map((p) => `${p.id}:${p.version}`).join(",");
      if (sig === inkSignature.current) return;
      inkSignature.current = sig;
      window.clearTimeout(recTimer.current);
      if (!pending.length) {
        setRec((r) => (r?.source === "auto" ? null : r));
        return;
      }
      if (!autoRecognizeRef.current) return;
      recTimer.current = window.setTimeout(() => {
        const latest = pendingLocalInk(api?.getSceneElements() ?? elements);
        if (!latest.length) return;
        const seed = latest.reduce((a, b) => (a.updated >= b.updated ? a : b));
        recognize(clusterAround(seed, latest), "auto");
      }, 650);
    },
    [api, pendingLocalInk, recognize],
  );

  useEffect(() => {
    autoRecognizeRef.current = autoRecognize;
    localStorage.setItem("mathlab-auto", autoRecognize ? "on" : "off");
    if (!autoRecognize) setRec((r) => (r?.source === "auto" ? null : r));
  }, [autoRecognize]);

  // --- actions on the recognition ----------------------------------------
  const dismiss = useCallback(() => {
    if (rec) for (const id of rec.ids) dismissed.current.add(id);
    reqSeq.current++;
    setRec(null);
  }, [rec]);

  const insertMath = useCallback(
    async (latex: string, replaceIds: string[], box: Box, existing?: ExcalidrawElement) => {
      if (!api || !latex.trim()) return;
      const color = existing?.strokeColor ?? api.getAppState().currentItemStrokeColor ?? "#1e1e1e";
      const rendered = await renderLatexToSvg(latex, color);
      const fileId = randomId(20) as FileId;
      api.addFiles([{ id: fileId, dataURL: rendered.dataURL as any, mimeType: "image/svg+xml", created: Date.now() }]);

      const targetH = Math.max(28, (box.y2 - box.y1) * 0.9);
      const scale = targetH / rendered.height;
      const width = rendered.width * scale;
      const height = rendered.height * scale;
      const x = box.x1;
      const y = (box.y1 + box.y2) / 2 - height / 2;

      const remove = new Set(replaceIds);
      const scene = api.getSceneElementsIncludingDeleted();
      let next: ExcalidrawElement[];
      let selectId: string;
      if (existing) {
        next = scene.map((el) =>
          el.id === existing.id
            ? newElementWith(el as any, { fileId, customData: { ...el.customData, latex }, width: (el.height * rendered.width) / rendered.height } as any)
            : el,
        );
        selectId = existing.id;
      } else {
        const [img] = convertToExcalidrawElements([
          { type: "image", fileId, x, y, width, height, customData: { latex } } as any,
        ]);
        next = [...scene.map((el) => (remove.has(el.id) ? newElementWith(el as any, { isDeleted: true }) : el)), img];
        selectId = img.id;
      }
      api.updateScene({
        elements: next,
        appState: { selectedElementIds: { [selectId]: true } } as any,
        captureUpdate: CaptureUpdateAction.IMMEDIATELY,
      });
      reqSeq.current++;
      setRec(null);
    },
    [api],
  );

  // --- overlay placement ----------------------------------------------------
  const anchor = (box: Box) => {
    if (!api) return null;
    const appState = api.getAppState();
    const tl = sceneCoordsToViewportCoords({ sceneX: box.x1, sceneY: box.y1 }, appState);
    const br = sceneCoordsToViewportCoords({ sceneX: box.x2, sceneY: box.y2 }, appState);
    return { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
  };
  void view; // re-render on scroll/zoom so overlays follow the canvas

  const selectionBox = selectedInk.length ? boxOf(selectedInk) : null;
  const mathBox = selectedMath ? boxOf([selectedMath]) : null;

  const shareLink = () => {
    navigator.clipboard?.writeText(location.href);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const rename = () => {
    const name = prompt("Your name on this board", me.name)?.trim();
    if (!name) return;
    const next = { ...me, name: name.slice(0, 40) };
    setMe(next);
    localStorage.setItem("mathlab-user", JSON.stringify(next));
    collabRef.current?.rename(next.name);
  };

  return (
    <div className="app">
      <Excalidraw
        excalidrawAPI={setApi}
        onChange={onChange}
        isCollaborating
        onPointerUpdate={({ pointer, button }) => api && collabRef.current?.onPointer(pointer, button, api.getAppState())}
        initialData={{ appState: { activeTool: { type: "freedraw" } as any, currentItemStrokeWidth: 1 } as any }}
        renderTopRightUI={() => (
          <div className="topbar">
            <span className={`dot ${connected ? "on" : "off"}`} title={connected ? "Connected" : "Offline"} />
            <div className="avatars">
              <button className="avatar me" style={{ background: me.color }} title={`${me.name} (you) — click to rename`} onClick={rename}>
                {me.name.slice(0, 1).toUpperCase()}
              </button>
              {users.map((u) => (
                <span key={u.id} className="avatar" style={{ background: u.color }} title={u.name}>
                  {u.name.slice(0, 1).toUpperCase()}
                </span>
              ))}
            </div>
            <button className="pill" onClick={shareLink}>{copied ? "Link copied" : "Share"}</button>
            <label className="pill toggle" title="Recognize handwriting automatically after you stop writing">
              <input type="checkbox" checked={autoRecognize} onChange={(e) => setAutoRecognize(e.target.checked)} />
              Math ink
            </label>
          </div>
        )}
      >
        <MainMenu>
          <MainMenu.DefaultItems.ClearCanvas />
          <MainMenu.DefaultItems.SaveAsImage />
          <MainMenu.DefaultItems.Export />
          <MainMenu.DefaultItems.ToggleTheme />
          <MainMenu.DefaultItems.ChangeCanvasBackground />
          <MainMenu.Separator />
          <MainMenu.Item onSelect={rename}>Rename me ({me.name})</MainMenu.Item>
          <MainMenu.Item onSelect={shareLink}>Copy room link</MainMenu.Item>
        </MainMenu>
      </Excalidraw>

      {rec && anchor(rec.box) && (
        <MathCard
          rec={rec}
          anchor={anchor(rec.box)!}
          onInsert={(latex) => insertMath(latex, rec.ids, rec.box)}
          onDismiss={dismiss}
        />
      )}

      {!rec && selectionBox && anchor(selectionBox) && (
        <button
          className="floating-action"
          style={{ left: anchor(selectionBox)!.left, top: Math.max(8, anchor(selectionBox)!.top - 44) }}
          onClick={() => recognize(selectedInk, "selection")}
        >
          ∑ Recognize {selectedInk.length} stroke{selectedInk.length > 1 ? "s" : ""}
        </button>
      )}

      {!rec && selectedMath && mathBox && anchor(mathBox) && (
        <MathCard
          rec={{ status: "ok", ids: [], box: mathBox, latex: selectedMath.customData!.latex, source: "selection", editing: true }}
          anchor={anchor(mathBox)!}
          onInsert={(latex) => insertMath(latex, [], mathBox, selectedMath)}
          onDismiss={() => api?.updateScene({ appState: { selectedElementIds: {} } as any })}
        />
      )}

      <div className="status">
        {health === null
          ? "Loading recognizer…"
          : health.ok
            ? `Recognizer ready (${health.backend === "browser" ? "in your browser" : "server"}) · valid CER ${((health.valid_cer ?? 0) * 100).toFixed(1)}%`
            : `Recognizer offline — ${health.error ?? ""}`}
        <span className="sep">·</span> room <code>{roomId}</code>
        {COLLAB_MODE === "local" && (
          <>
            <span className="sep">·</span> demo: syncs between tabs of this browser
          </>
        )}
      </div>
    </div>
  );
}
