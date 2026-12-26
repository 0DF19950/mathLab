import katex from "katex";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Box } from "./ink";

export type Recognition = {
  status: "loading" | "ok" | "error";
  ids: string[];
  box: Box;
  latex: string;
  confidence?: number;
  ms?: number;
  error?: string;
  source: "auto" | "selection";
  editing?: boolean;
};

type Props = {
  rec: Recognition;
  anchor: { left: number; top: number; right: number; bottom: number };
  onInsert: (latex: string) => void | Promise<void>;
  onDismiss: () => void;
};

/** Floating card above the handwriting: live LaTeX preview, editable source, insert. */
export function MathCard({ rec, anchor, onInsert, onDismiss }: Props) {
  const [latex, setLatex] = useState(rec.latex);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setLatex(rec.latex);
    setErr(null);
  }, [rec.latex, rec.status]);

  const html = useMemo(() => {
    if (!latex) return "";
    try {
      return katex.renderToString(latex, { throwOnError: true, displayMode: false });
    } catch {
      return katex.renderToString(latex, { throwOnError: false, displayMode: false });
    }
  }, [latex]);

  const insert = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onInsert(latex);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  const CARD_H = 112;
  const top = anchor.top - CARD_H - 12 > 8 ? anchor.top - CARD_H - 12 : anchor.bottom + 12;
  const left = Math.min(Math.max(8, anchor.left), window.innerWidth - 380);

  return (
    <>
      {!rec.editing && (
        <div
          className="ink-outline"
          style={{ left: anchor.left - 6, top: anchor.top - 6, width: anchor.right - anchor.left + 12, height: anchor.bottom - anchor.top + 12 }}
        />
      )}
      <div
        className="math-card"
        style={{ left, top }}
        onKeyDown={(e) => {
          if (e.key === "Escape") onDismiss();
          e.stopPropagation(); // keep Excalidraw shortcuts out of the input
        }}
      >
        {rec.status === "loading" && <div className="muted">Recognizing…</div>}
        {rec.status === "error" && <div className="error">Recognition failed: {rec.error}</div>}
        {rec.status === "ok" && (
          <>
            <div className="preview" dangerouslySetInnerHTML={{ __html: html || "<span class='muted'>(nothing recognized)</span>" }} />
            <div className="row">
              <input
                ref={inputRef}
                className="latex"
                value={latex}
                spellCheck={false}
                onChange={(e) => setLatex(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && insert()}
                aria-label="LaTeX"
              />
            </div>
            <div className="row actions">
              {rec.confidence !== undefined && (
                <span className="muted" title="Mean per-frame probability of the decoded path">
                  {(rec.confidence * 100).toFixed(0)}% conf · {rec.ms} ms
                </span>
              )}
              <span className="spacer" />
              <button onClick={() => navigator.clipboard?.writeText(latex)} title="Copy LaTeX">Copy</button>
              <button onClick={onDismiss}>{rec.editing ? "Close" : "Dismiss"}</button>
              <button className="primary" disabled={busy || !latex.trim()} onClick={insert}>
                {rec.editing ? "Update" : "Convert"}
              </button>
            </div>
            {err && <div className="error">{err}</div>}
          </>
        )}
      </div>
    </>
  );
}
