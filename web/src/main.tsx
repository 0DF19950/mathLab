import "@excalidraw/excalidraw/index.css";
import "katex/dist/katex.min.css";
import "./styles.css";
import { createRoot } from "react-dom/client";
import App from "./App";

createRoot(document.getElementById("root")!).render(<App />);

// Switching rooms by editing the URL hash should load that room.
window.addEventListener("hashchange", () => location.reload());
