"use strict";
const $ = (id) => document.getElementById(id);
let job = null, page = 0;

function show(el, on) { el.hidden = !on; }

async function init() {
  try {
    const s = await (await fetch("/api/status")).json();
    $("limit-hint").textContent = `Up to ${s.max_upload_mb} MB. Files are deleted automatically after ${s.ttl_minutes} minutes.`;
    show($("ocr-warning"), !s.ocr_available);
  } catch (e) { /* server not ready; the upload will report it */ }
}

function setBusy(on, text) {
  show($("busy"), on);
  if (text) $("busy-text").textContent = text;
  $("drop").style.pointerEvents = on ? "none" : "";
  $("drop").style.opacity = on ? ".6" : "";
}

function showError(msg) { $("error").textContent = msg; show($("error"), !!msg); }

async function upload(file) {
  if (!file) return;
  showError("");
  setBusy(true, `Finding personal data in ${file.name}… scanned pages take longer.`);
  const body = new FormData();
  body.append("file", file);
  try {
    const res = await fetch("/api/redact", { method: "POST", body });
    const data = await res.json().catch(() => ({ error: "The server sent an unexpected reply." }));
    if (!res.ok) throw new Error(data.error || "Redaction failed.");
    job = data; page = 0;
    renderResult();
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
    $("file").value = "";
  }
}

function renderResult() {
  show($("upload-view"), false);
  show($("result-view"), true);
  $("result-title").textContent = job.name;
  const n = job.redactions;
  $("result-summary").textContent = n === 0
    ? "No personal data was found. Check the preview before relying on that."
    : `${n} item${n === 1 ? "" : "s"} redacted${job.kind === "pdf" ? `, across ${job.pages} page${job.pages === 1 ? "" : "s"}` : ""}.`;
  $("download").href = `/api/download/${job.job}`;
  $("download").setAttribute("download", job.download_name);

  const w = $("warnings");
  w.replaceChildren(...job.warnings.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
  show(w, job.warnings.length > 0);
  show($("pager"), job.kind === "pdf" && job.pages > 1);
  renderPanes();
}

async function renderPanes() {
  for (const side of ["original", "redacted"]) {
    const pane = $(`pane-${side}`);
    if (job.kind === "pdf" || job.kind === "image") {
      const img = new Image();
      img.alt = `${side} ${job.kind === "pdf" ? "page " + (page + 1) : "image"}`;
      img.src = `/api/preview/${job.job}/${side}/${page}`;
      pane.replaceChildren(img);
    } else {
      const pre = document.createElement("pre");
      pre.textContent = "Loading…";
      pane.replaceChildren(pre);
      const res = await fetch(`/api/text/${job.job}/${side}`);
      pre.textContent = res.ok ? (await res.json()).text : "Preview not available.";
    }
  }
  $("page-label").textContent = `Page ${page + 1} of ${job.pages}`;
  $("prev").disabled = page === 0;
  $("next").disabled = page >= job.pages - 1;
}

function reset() {
  job = null;
  show($("result-view"), false);
  show($("upload-view"), true);
  showError("");
}

document.addEventListener("DOMContentLoaded", () => {
  init();
  const drop = $("drop");
  $("file").addEventListener("change", (e) => upload(e.target.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
  $("prev").addEventListener("click", () => { if (page > 0) { page--; renderPanes(); } });
  $("next").addEventListener("click", () => { if (page < job.pages - 1) { page++; renderPanes(); } });
  $("again").addEventListener("click", reset);
  $("delete").addEventListener("click", async () => {
    if (job) await fetch(`/api/delete/${job.job}`, { method: "POST" });
    reset();
    showError("");
    $("privacy").textContent = "File deleted from this computer's temporary storage.";
  });
});
