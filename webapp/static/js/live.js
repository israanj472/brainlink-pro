/* ==========================================================================
   BrainLink Pro — page « Casque en direct »
   Connexion BLE, graphiques temps réel et prédiction glissante.
   ========================================================================== */

const BAND_NAMES = ["Delta", "Theta", "Alpha bas", "Alpha haut", "Beta bas", "Beta haut", "Gamma bas", "Gamma moyen"];

let pollTimer = null;
let lastError = null;
let chartsReady = { raw: false, bands: false, indicators: false };

function bandColor(i) {
  const colors = ["#72d6a0", "#0a9a64", "#9ce9bf", "#3f8f6b", "#087a50", "#2a5a43", "#cff7e0", "#899b90"];
  return colors[i % colors.length];
}

function setStatusBadge(text, tone) {
  const badge = el("stateBadge");
  badge.textContent = text;
  badge.className = "badge " + tone + " nowrap";
  const top = el("liveTopBadge");
  top.innerHTML = '<span class="dot-sm"></span> ' + text;
  top.className = "badge " + tone + " nowrap";
}

function renderStatus(s) {
  const dot = el("liveDot");
  const title = el("liveTitle");
  const subtitle = el("liveSubtitle");
  const hint = el("liveHint");
  const connect = el("btnConnect");
  const disconnect = el("btnDisconnect");
  const scan = el("btnScan");

  if (window.LIVE_REMOTE) {
    dot.dataset.status = "disconnected";
    setStatusBadge("Local uniquement", "muted");
    title.textContent = "Casque Bluetooth : ordinateur local uniquement";
    subtitle.textContent = "La version en ligne du site ne peut pas se connecter au BrainLink Pro. Lancez le site sur votre PC pour le mode temps réel.";
    hint.textContent = "Toutes les autres pages — données EEG, analyses, modèles et prédictions sur fichier Excel — restent pleinement disponibles en ligne.";
    hint.className = "alert info mt-2";
    scan.disabled = true;
    connect.disabled = true;
    disconnect.disabled = true;
    return;
  }

  dot.dataset.status = s.status;
  connect.disabled = ["scanning", "connecting", "connected"].includes(s.status);
  disconnect.disabled = !["connected", "connecting", "scanning", "error"].includes(s.status);
  scan.disabled = ["scanning", "connecting", "connected"].includes(s.status);

  const badgeTone = s.status === "connected" ? "mint" : (s.status === "error" ? "amber" : "muted");

  if (s.status === "connected") {
    setStatusBadge("En direct", badgeTone);
    title.textContent = "Casque connecté";
    const seconds = s.connected_seconds !== null ? ` · ${Math.round(s.connected_seconds)} s` : "";
    const flux = s.last_data_age === null ? " · en attente du flux" : (s.last_data_age > 4 ? ` · dernier paquet il y a ${s.last_data_age.toFixed(1)} s` : " · flux actif");
    subtitle.textContent = `${s.device || "BrainLink Pro"}${s.address ? " · " + s.address : ""}${seconds}${flux}`;
    hint.textContent = "Le casque est connecté. Placez le capteur frontal, restez immobile et attendez une qualité proche de 0.";
    hint.className = "alert info mt-2";
  } else if (s.status === "scanning") {
    setStatusBadge("Recherche…", "muted");
    title.textContent = "Recherche du casque…";
    subtitle.textContent = "Le Bluetooth scanne les périphériques à proximité (quelques secondes).";
    hint.textContent = "Si le casque n'apparaît pas : vérifiez qu'il est allumé et qu'aucune autre application ne le monopolise.";
    hint.className = "alert info mt-2";
  } else if (s.status === "connecting") {
    setStatusBadge("Connexion…", "muted");
    title.textContent = "Connexion au casque…";
    subtitle.textContent = s.address ? `Ouverture de la connexion BLE vers ${s.address}.` : "Connexion Bluetooth en cours.";
    hint.textContent = "Windows peut demander une autorisation Bluetooth. Acceptez-la pour poursuivre.";
    hint.className = "alert info mt-2";
  } else if (s.status === "error") {
    setStatusBadge("Erreur", "amber");
    title.textContent = "Connexion impossible";
    subtitle.textContent = s.error || "Le casque n'a pas pu être joint.";
    hint.textContent = "Allumez le casque, vérifiez le Bluetooth Windows, puis réessayez. Vous pouvez aussi saisir son adresse BLE manuellement.";
    hint.className = "alert warn mt-2";
  } else {
    setStatusBadge("Déconnecté", "muted");
    title.textContent = "Connecter le casque BrainLink Pro";
    subtitle.textContent = "Allumez le casque, activez le Bluetooth de l'ordinateur, puis lancez un scan.";
    hint.textContent = "Le casque ne peut être connecté qu'à une seule application à la fois. Fermez MATLAB ou NeuroSky avant de vous connecter ici.";
    hint.className = "alert info mt-2";
  }
}

function renderKpis(s) {
  el("liveAttention").textContent = s.attention === null ? "—" : s.attention;
  el("liveMeditation").textContent = s.meditation === null ? "—" : s.meditation;
  el("liveQuality").textContent = s.quality === null ? "—" : s.quality;
  el("liveQualityLabel").textContent = s.quality_label || "En attente du casque";
  el("liveSamples").textContent = (s.samples || 0).toLocaleString("fr-FR");
  el("livePackets").textContent = (s.power_packets || 0).toLocaleString("fr-FR");
  el("liveBattery").textContent = s.battery === null || s.battery === undefined
    ? "Fenêtre de prédiction : 10 s"
    : `Batterie : ${s.battery} % · fenêtre 10 s`;
  el("rawBadge").textContent = s.samples > 0 ? `${s.samples.toLocaleString("fr-FR")} échantillons` : "512 Hz";
}

function emptyLayout(message) {
  return baseLayout({
    margin: { l: 52, r: 18, t: 10, b: 38 },
    xaxis: { visible: false },
    yaxis: { visible: false },
    annotations: [{
      text: message,
      x: 0.5, y: 0.5, xref: "paper", yref: "paper",
      showarrow: false,
      font: { color: "#6f857a", size: 12 },
    }],
  });
}

function renderCharts(s) {
  // --- Signal brut -----------------------------------------------------
  const rawNode = el("chartRaw");
  if (s.raw && s.raw.length > 2) {
    const traces = [{
      type: "scattergl",
      mode: "lines",
      x: s.raw_time,
      y: s.raw,
      line: { color: "#72d6a0", width: 1.4 },
      fill: "tozeroy",
      fillcolor: "rgba(8,122,80,.10)",
      hovertemplate: "t = %{x:.2f} s<br>EEG = %{y:.1f}<extra></extra>",
    }];
    const layout = baseLayout({
      margin: { l: 56, r: 14, t: 8, b: 38 },
      showlegend: false,
      xaxis: { title: { text: "Temps (s)", font: { size: 11 } }, gridcolor: "rgba(18,61,43,.55)", color: "#899b90" },
      yaxis: { title: { text: "Amplitude", font: { size: 11 } }, gridcolor: "rgba(18,61,43,.55)", color: "#899b90" },
    });
    if (chartsReady.raw) Plotly.react(rawNode, traces, layout, EEG.plotlyConfig);
    else { Plotly.newPlot(rawNode, traces, layout, EEG.plotlyConfig); chartsReady.raw = true; }
  } else if (!chartsReady.raw) {
    Plotly.newPlot(rawNode, [], emptyLayout("En attente du flux EEG…"), EEG.plotlyConfig);
    chartsReady.raw = true;
  }

  // --- Bandes de puissance --------------------------------------------
  const bandNode = el("chartBandsLive");
  const power = s.power && s.power.length ? s.power[s.power.length - 1] : null;
  if (power && power.length === 8) {
    const total = power.reduce((a, b) => a + b, 0) || 1;
    const traces = [{
      type: "bar",
      x: BAND_NAMES,
      y: power,
      marker: { color: power.map((_, i) => bandColor(i)), line: { width: 0 } },
      text: power.map(v => (100 * v / total).toFixed(1) + " %"),
      textposition: "outside",
      textfont: { color: "#9fb4a8", size: 10 },
      cliponaxis: false,
      hovertemplate: "%{x}<br>%{y:.0f}<extra></extra>",
    }];
    const layout = baseLayout({
      margin: { l: 58, r: 14, t: 22, b: 56 },
      showlegend: false,
      xaxis: { tickangle: -28, gridcolor: "rgba(0,0,0,0)", color: "#899b90", tickfont: { size: 10 } },
      yaxis: { title: { text: "Puissance", font: { size: 11 } }, gridcolor: "rgba(18,61,43,.55)", color: "#899b90", tickformat: ".2s" },
    });
    if (chartsReady.bands) Plotly.react(bandNode, traces, layout, EEG.plotlyConfig);
    else { Plotly.newPlot(bandNode, traces, layout, EEG.plotlyConfig); chartsReady.bands = true; }
  } else if (!chartsReady.bands) {
    Plotly.newPlot(bandNode, [], emptyLayout("En attente des bandes de puissance…"), EEG.plotlyConfig);
    chartsReady.bands = true;
  }

  // --- Attention / méditation -----------------------------------------
  const indNode = el("chartIndicators");
  const att = s.attention_series || { time: [], values: [] };
  const med = s.meditation_series || { time: [], values: [] };
  if ((att.values && att.values.length) || (med.values && med.values.length)) {
    const traces = [
      {
        type: "scatter", mode: "lines", name: "Attention",
        x: att.time, y: att.values,
        line: { color: "#72d6a0", width: 2 },
        hovertemplate: "t = %{x:.1f} s<br>Attention = %{y}<extra></extra>",
      },
      {
        type: "scatter", mode: "lines", name: "Méditation",
        x: med.time, y: med.values,
        line: { color: "#4fa8c9", width: 2, dash: "dot" },
        hovertemplate: "t = %{x:.1f} s<br>Méditation = %{y}<extra></extra>",
      },
    ];
    const layout = baseLayout({
      margin: { l: 46, r: 14, t: 8, b: 38 },
      yaxis: { title: { text: "Score", font: { size: 11 } }, range: [0, 100], gridcolor: "rgba(18,61,43,.55)", color: "#899b90" },
      xaxis: { title: { text: "Temps (s)", font: { size: 11 } }, gridcolor: "rgba(18,61,43,.55)", color: "#899b90" },
      legend: { orientation: "h", y: 1.12, x: 0, font: { color: "#b6c6bc" } },
    });
    if (chartsReady.indicators) Plotly.react(indNode, traces, layout, EEG.plotlyConfig);
    else { Plotly.newPlot(indNode, traces, layout, EEG.plotlyConfig); chartsReady.indicators = true; }
  } else if (!chartsReady.indicators) {
    Plotly.newPlot(indNode, [], emptyLayout("En attente des indicateurs…"), EEG.plotlyConfig);
    chartsReady.indicators = true;
  }
}

function renderPrediction(s) {
  const p = s.prediction || {};
  const label = el("predLabel");
  const meta = el("predMeta");
  const badge = el("predBadge");

  if (!p.ready) {
    label.textContent = "Fenêtre en cours…";
    label.className = "prediction-state waiting";
    badge.textContent = "En attente";
    badge.className = "badge muted spacer";
    meta.textContent = p.reason || "La prédiction démarre après quelques paquets de bandes.";
    el("predRest").textContent = "—";
    el("predConc").textContent = "—";
    el("barRest").style.width = "0%";
    el("barConc").style.width = "0%";
    return;
  }

  label.textContent = p.label;
  label.className = "prediction-state " + (p.prediction === 1 ? "focus" : "calm");
  badge.textContent = "Prédiction";
  badge.className = "badge mint spacer";
  meta.textContent = `${p.n_packets} paquets · fenêtre ${p.window_seconds} s · ${p.model_name}` +
    (p.confidence !== null && p.confidence !== undefined ? ` · confiance ${(p.confidence * 100).toFixed(1)} %` : "");

  const proba = p.proba || null;
  if (proba) {
    const rest = Number(proba["0"]);
    const conc = Number(proba["1"]);
    el("predRest").textContent = Number.isFinite(rest) ? (rest * 100).toFixed(1) + " %" : "—";
    el("predConc").textContent = Number.isFinite(conc) ? (conc * 100).toFixed(1) + " %" : "—";
    el("barRest").style.width = Number.isFinite(rest) ? Math.round(rest * 100) + "%" : "0%";
    el("barConc").style.width = Number.isFinite(conc) ? Math.round(conc * 100) + "%" : "0%";
  } else {
    el("predRest").textContent = "—";
    el("predConc").textContent = "—";
    el("barRest").style.width = "0%";
    el("barConc").style.width = "0%";
  }
}

function render(s) {
  renderStatus(s);
  renderKpis(s);
  renderCharts(s);
  renderPrediction(s);
  if (s.error && !window.LIVE_REMOTE && s.error !== lastError) {
    lastError = s.error;
    toast(s.error, "warn");
  }
  if (!s.error) lastError = null;
}

async function poll() {
  try {
    const model = el("liveModel").value;
    const s = await api("/api/live/state?model=" + encodeURIComponent(model));
    render(s);
  } catch (err) {
    console.error(err);
  } finally {
    // En ligne, le Bluetooth est désactivé : un seul appel suffit.
    if (!window.LIVE_REMOTE) pollTimer = setTimeout(poll, 700);
  }
}

async function scanDevices() {
  const btn = el("btnScan");
  const original = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Scan…';
  try {
    const res = await api("/api/live/scan");
    const select = el("bleDevices");
    select.innerHTML = "";
    if (!res.devices || !res.devices.length) {
      select.innerHTML = '<option value="">Aucun appareil trouvé</option>';
      toast("Aucun appareil BLE trouvé. Vérifiez le Bluetooth et allumez le casque.", "warn");
    } else {
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "— Sélectionner un appareil —";
      select.appendChild(placeholder);
      res.devices.forEach(d => {
        const opt = document.createElement("option");
        opt.value = d.address;
        const signal = d.rssi === null || d.rssi === undefined ? "" : ` · ${d.rssi} dBm`;
        opt.textContent = `${d.brainlink ? "★ " : ""}${d.name || "Appareil sans nom"} · ${d.address}${signal}`;
        select.appendChild(opt);
      });
      const brainlink = res.devices.find(d => d.brainlink);
      if (brainlink) {
        select.value = brainlink.address;
        toast("Casque BrainLink Pro détecté.", "info");
      } else {
        toast(`${res.devices.length} appareil(s) détecté(s).`, "info");
      }
    }
  } catch (err) {
    toast(err.message, "warn");
  } finally {
    btn.disabled = false;
    btn.innerHTML = original;
  }
}

async function connect() {
  const address = (el("bleDevices").value || el("liveAddress").value || "").trim() || null;
  el("btnConnect").disabled = true;
  try {
    const res = await api("/api/live/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ address }),
    });
    if (res.status) toast("Connexion lancée…", "info");
    lastError = null;
  } catch (err) {
    toast(err.message, "warn");
    el("btnConnect").disabled = false;
  }
}

async function disconnect() {
  try {
    await api("/api/live/disconnect", { method: "POST" });
    toast("Casque déconnecté.", "info");
  } catch (err) {
    toast(err.message, "warn");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  el("btnScan").addEventListener("click", scanDevices);
  el("btnConnect").addEventListener("click", connect);
  el("btnDisconnect").addEventListener("click", disconnect);
  el("liveModel").addEventListener("change", () => {
    el("predLabel").textContent = "Fenêtre en cours…";
    el("predMeta").textContent = "Changement de modèle : recalcul de la fenêtre…";
  });
  // Premier rendu des graphiques vides puis interrogation du serveur.
  renderCharts({ raw: [], power: [], attention_series: { time: [], values: [] }, meditation_series: { time: [], values: [] } });
  poll();
});
