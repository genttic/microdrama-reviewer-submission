const $ = (s) => document.querySelector(s);
const views = ["uploadView", "progressView", "errorView", "reviewView"];
function show(id) { views.forEach((v) => $("#" + v).classList.toggle("hidden", v !== id)); $("#newReview").classList.toggle("hidden", id === "uploadView"); }
function fmt(t) { const m = Math.floor(t / 60); const s = (t - m * 60).toFixed(1).padStart(4, "0"); return `${m}:${s}`; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

let file = null, job = null, issues = [], sev = "all", view = "all", cats = new Set(), pollTimer = null, videoSet = false;

// ---------------------------------------------------------------------------- upload
const drop = $("#drop");
$("#file").addEventListener("change", (e) => pick(e.target.files[0]));
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); });
function pick(f) {
  if (!f) return;
  file = f;
  $("#dropText").textContent = `${f.name} · ${(f.size / 1048576).toFixed(1)} MB`;
  $("#startBtn").disabled = false;
}
$("#startBtn").addEventListener("click", upload);

async function upload() {
  $("#startBtn").disabled = true; $("#uploadErr").classList.add("hidden");
  const box = $("#uploadProg"); box.classList.remove("hidden");
  const bar = box.querySelector(".bar span"), txt = box.querySelector("p");
  try {
    let r = await fetch("/api/upload/init", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, size: file.size }) });
    if (!r.ok) throw new Error((await r.json()).detail || "Upload refused");
    const { upload_id, chunk_size } = await r.json();
    let offset = 0, tries = 0;
    while (offset < file.size) {
      const chunk = file.slice(offset, offset + chunk_size);
      try {
        r = await fetch(`/api/upload/${upload_id}/chunk?offset=${offset}`, { method: "PUT", body: chunk });
        if (r.status === 409) { offset = (await r.json()).received; continue; }
        if (!r.ok) throw new Error("chunk failed");
        offset = (await r.json()).received; tries = 0;
      } catch (e) {
        if (++tries > 5) throw new Error("Upload interrupted. Please try again.");
        await new Promise((res) => setTimeout(res, 1500 * tries));
      }
      bar.style.width = `${(100 * offset / file.size).toFixed(1)}%`;
      txt.textContent = `Uploading… ${(offset / 1048576).toFixed(1)} of ${(file.size / 1048576).toFixed(1)} MB`;
    }
    r = await fetch(`/api/upload/${upload_id}/complete`, { method: "POST" });
    if (!r.ok) throw new Error((await r.json()).detail || "Could not start the review");
    const { job_id } = await r.json();
    history.replaceState(null, "", `/?job=${job_id}`);
    poll(job_id);
  } catch (e) {
    $("#uploadErr").textContent = e.message; $("#uploadErr").classList.remove("hidden");
    $("#startBtn").disabled = false; box.classList.add("hidden");
  }
}

// ---------------------------------------------------------------------------- progress
async function poll(id) {
  clearTimeout(pollTimer);
  let j;
  try {
    const r = await fetch(`/api/jobs/${id}`);
    if (r.status === 404) { $("#errorText").textContent = "This review does not exist."; show("errorView"); return; }
    j = await r.json();
  } catch { pollTimer = setTimeout(() => poll(id), 4000); return; }
  job = j;
  if (j.status === "done") { renderReview(j); return; }
  if (j.status === "error") { $("#errorText").textContent = j.error || "Unknown error"; show("errorView"); return; }
  show("progressView");
  $("#progTitle").textContent = `Reviewing ${j.filename}`;
  $("#progStage").textContent = j.status === "queued" ? `Waiting in queue (position ${j.queue_position || 1})` : j.stage;
  $("#progBar").style.width = `${Math.round(100 * (j.progress || 0))}%`;
  const el = Math.round(Date.now() / 1000 - j.created);
  const dur = j.info && j.info.duration ? ` · episode ${fmt(j.info.duration)}` : "";
  $("#progMeta").textContent = `${Math.floor(el / 60)}m ${el % 60}s elapsed${dur} · usually 5-10 minutes on one GPU`;
  pollTimer = setTimeout(() => poll(id), 2000);
}

// ---------------------------------------------------------------------------- review
const video = $("#video");
function renderReview(j) {
  show("reviewView");
  issues = j.issues || [];
  if (!videoSet) { video.src = j.video_url; videoSet = true; }
  const mins = j.review_seconds ? `${Math.floor(j.review_seconds / 60)}m ${Math.round(j.review_seconds % 60)}s` : "";
  const ser = j.series ? ` · recognised series: ${j.series}` : "";
  $("#videoMeta").textContent = `${j.filename} · ${fmt(j.info.duration)} · reviewed in ${mins} · $0 (local models)${ser}`;
  const nTop = issues.filter((i) => (i.tier || 1) === 1).length;
  $("#viewFilter").querySelector('[data-view="top"]').textContent = `Top notes · ${nTop}`;
  $("#viewFilter").querySelector('[data-view="all"]').textContent = `All notes · ${issues.length}`;
  drawChips();
  drawList();
}
function inView() { return issues.filter((i) => view === "all" || (i.tier || 1) === 1); }
function drawChips() {
  const counts = {};
  inView().forEach((i) => (counts[i.category] = (counts[i.category] || 0) + 1));
  [...cats].forEach((c) => { if (!counts[c]) cats.delete(c); });
  $("#catFilter").innerHTML = Object.entries(counts).sort((a, b) => b[1] - a[1])
    .map(([c, n]) => `<button class="chip${cats.has(c) ? " on" : ""}" data-cat="${esc(c)}">${esc(c)} · ${n}</button>`).join("");
  document.querySelectorAll("#catFilter .chip").forEach((b) => b.addEventListener("click", () => {
    const c = b.dataset.cat; cats.has(c) ? cats.delete(c) : cats.add(c); b.classList.toggle("on"); drawList();
  }));
}
function visible() { return inView().filter((i) => (sev === "all" || i.severity === sev) && (!cats.size || cats.has(i.category))); }
function drawList() {
  const list = visible();
  $("#count").textContent = list.length;
  $("#issues").innerHTML = list.map((i) => `
    <li class="issue" data-t="${i.t}">
      <div class="tc">${fmt(i.t)}</div>
      <div><div class="meta"><span class="sev ${i.severity}">${i.severity}</span><span>${esc(i.category)}</span></div>
      <p class="desc">${esc(i.description)}</p></div>
    </li>`).join("");
  document.querySelectorAll(".issue").forEach((li) => li.addEventListener("click", () => {
    video.currentTime = Math.max(0, parseFloat(li.dataset.t));
    video.pause();
    mark(li);
    if (window.innerWidth < 820) video.scrollIntoView({ behavior: "smooth", block: "start" });
  }));
}
function mark(li) { document.querySelectorAll(".issue.active").forEach((x) => x.classList.remove("active")); if (li) li.classList.add("active"); }
video.addEventListener("timeupdate", () => {
  if (video.paused) return;
  const t = video.currentTime;
  let best = null;
  document.querySelectorAll(".issue").forEach((li) => { const it = parseFloat(li.dataset.t); if (it <= t + 0.2 && t - it < 2.5) best = li; });
  if (best && !best.classList.contains("active")) { mark(best); best.scrollIntoView({ block: "nearest" }); }
});
document.querySelectorAll("#viewFilter button").forEach((b) => b.addEventListener("click", () => {
  view = b.dataset.view; document.querySelectorAll("#viewFilter button").forEach((x) => x.classList.toggle("on", x === b));
  drawChips(); drawList();
}));
document.querySelectorAll("#sevFilter button").forEach((b) => b.addEventListener("click", () => {
  sev = b.dataset.sev; document.querySelectorAll("#sevFilter button").forEach((x) => x.classList.toggle("on", x === b)); drawList();
}));
$("#copyBtn").addEventListener("click", async () => {
  const txt = visible().map((i) => `${fmt(i.t)}  [${i.severity}] ${i.category}: ${i.description}`).join("\n");
  try { await navigator.clipboard.writeText(txt); $("#copyBtn").textContent = "Copied"; setTimeout(() => ($("#copyBtn").textContent = "Copy as text"), 1500); } catch {}
});

// ---------------------------------------------------------------------------- boot
const qid = new URLSearchParams(location.search).get("job");
if (qid) poll(qid); else show("uploadView");
