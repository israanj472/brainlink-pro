/* ==========================================================================
   BrainLink Pro — utilitaires front partagés
   ========================================================================== */

const EEG = {
  colors: {
    bg: "#080b09",
    panel: "#101713",
    forest: "#123d2b",
    emerald: "#087a50",
    mint: "#72d6a0",
    mintSoft: "#9ce9bf",
    text: "#e8f0eb",
    muted: "#899b90",
    grid: "rgba(18, 61, 43, 0.55)",
    axis: "rgba(137, 155, 144, 0.75)",
  },
  plotlyConfig: { displayModeBar: false, responsive: true },
  colorscale: [
    [0.0, "#050806"],
    [0.22, "#0d2b1f"],
    [0.45, "#123d2b"],
    [0.68, "#087a50"],
    [0.86, "#72d6a0"],
    [1.0, "#d9ffe9"],
  ],
};

function baseLayout(extra = {}) {
  const c = EEG.colors;
  return Object.assign(
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, Segoe UI, system-ui, sans-serif", color: "#d4e2d9", size: 12 },
      margin: { l: 52, r: 18, t: 26, b: 42 },
      hoverlabel: { bgcolor: "#101713", bordercolor: "#1c3a2c", font: { color: "#e8f0eb" } },
      xaxis: { gridcolor: c.grid, zerolinecolor: c.grid, color: c.axis, linecolor: c.grid },
      yaxis: { gridcolor: c.grid, zerolinecolor: c.grid, color: c.axis, linecolor: c.grid },
      legend: { bgcolor: "rgba(0,0,0,0)", font: { color: "#b6c6bc" }, orientation: "h", y: -0.18 },
      colorway: ["#72d6a0", "#0a9a64", "#4f9a76", "#9ce9bf", "#2a5a43"],
      bargap: 0.42,
    },
    extra
  );
}

async function api(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error("HTTP " + res.status + " — " + url);
  return res.json();
}

function el(id) {
  return document.getElementById(id);
}

function fmt(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(digits);
}

function pct(v, digits = 1) {
  if (v === null || v === undefined) return "—";
  return (Number(v) * 100).toFixed(digits) + " %";
}

function setLoading(id, on = true) {
  const node = el(id);
  if (node) node.innerHTML = on ? '<span class="spinner"></span> Chargement…' : "";
}

function toast(message, tone = "info") {
  let host = el("toastHost");
  if (!host) {
    host = document.createElement("div");
    host.id = "toastHost";
    host.className = "toast-host";
    document.body.appendChild(host);
  }
  const t = document.createElement("div");
  t.className = "toast " + tone;
  t.textContent = message;
  host.appendChild(t);
  setTimeout(() => t.classList.add("show"), 10);
  setTimeout(() => {
    t.classList.remove("show");
    setTimeout(() => t.remove(), 260);
  }, 4200);
}

function bandFill(name) {
  return {
    Delta: "rgba(114, 214, 160, 0.85)",
    Theta: "rgba(10, 154, 100, 0.85)",
    LowAlpha: "rgba(156, 233, 191, 0.85)",
    HighAlpha: "rgba(63, 143, 107, 0.85)",
    LowBeta: "rgba(8, 122, 80, 0.9)",
    HighBeta: "rgba(42, 90, 67, 0.9)",
    LowGamma: "rgba(207, 247, 224, 0.75)",
    MidGamma: "rgba(137, 155, 144, 0.75)",
  }[name] || "#72d6a0";
}

document.addEventListener("DOMContentLoaded", () => {
  const toggle = el("navToggle");
  const sidebar = el("sidebar");
  const scrim = el("sidebarScrim");
  const close = () => {
    if (sidebar) sidebar.classList.remove("open");
    if (scrim) scrim.classList.remove("show");
  };
  if (toggle && sidebar) {
    toggle.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      if (scrim) scrim.classList.toggle("show", open);
    });
  }
  if (scrim) scrim.addEventListener("click", close);
  document.querySelectorAll(".nav-item").forEach((a) => a.addEventListener("click", close));
});
