// LaTeX -> standalone SVG using MathJax (lazy-loaded: it is ~1.5 MB).

type Converter = (latex: string) => string;
let converterPromise: Promise<Converter> | null = null;

async function loadConverter(): Promise<Converter> {
  // mathjax-full reads its version via eval("require") unless this global exists.
  (globalThis as any).PACKAGE_VERSION ??= "3.2.1";
  const [{ mathjax }, { TeX }, { SVG }, { liteAdaptor }, { RegisterHTMLHandler }, { AllPackages }] =
    await Promise.all([
      import("mathjax-full/js/mathjax.js"),
      import("mathjax-full/js/input/tex.js"),
      import("mathjax-full/js/output/svg.js"),
      import("mathjax-full/js/adaptors/liteAdaptor.js"),
      import("mathjax-full/js/handlers/html.js"),
      import("mathjax-full/js/input/tex/AllPackages.js"),
    ]);
  const adaptor = liteAdaptor();
  RegisterHTMLHandler(adaptor);
  const doc = mathjax.document("", {
    InputJax: new TeX({ packages: AllPackages }),
    OutputJax: new SVG({ fontCache: "none" }),
  });
  return (latex: string) => adaptor.innerHTML(doc.convert(latex, { display: true }) as any);
}

const EX_PX = 8; // 1ex at a 16px font

export type RenderedMath = { svg: string; width: number; height: number; dataURL: string };

export async function renderLatexToSvg(latex: string, color = "#1e1e1e"): Promise<RenderedMath> {
  converterPromise ??= loadConverter().catch((e) => {
    converterPromise = null; // allow a retry
    throw e;
  });
  const convert = await converterPromise;
  let svg = convert(latex);
  if (svg.includes("data-mjx-error") || svg.includes('fill="red"')) {
    throw new Error("LaTeX could not be rendered");
  }
  const w = parseFloat(/width="([\d.]+)ex"/.exec(svg)?.[1] ?? "10") * EX_PX;
  const h = parseFloat(/height="([\d.]+)ex"/.exec(svg)?.[1] ?? "3") * EX_PX;
  svg = svg
    .replace(/width="[\d.]+ex"/, `width="${w.toFixed(2)}"`)
    .replace(/height="[\d.]+ex"/, `height="${h.toFixed(2)}"`)
    .replace(/style="[^"]*"/, "")
    .replaceAll("currentColor", color);
  if (!svg.includes('xmlns="http://www.w3.org/2000/svg"')) {
    svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"');
  }
  const dataURL = "data:image/svg+xml;base64," + btoa(unescape(encodeURIComponent(svg)));
  return { svg, width: w, height: h, dataURL };
}
