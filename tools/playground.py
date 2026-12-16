"""A small web page for trying Moondream on any photo.

    python -m tools.playground          # then open http://localhost:8765

Pick or drop a photo, type a request, see the dots. Requests are understood the
same way as the live box ("where are my keys", "show me every cap", "how many
bottles"). A short name on its own ("window") is pointed at directly; any other
question ("what is on the table?") gets a written answer from Moondream.

"Look closer" (on by default) searches big photos in tiles at full detail, then
zooms in on every dot and searches again; dots not found again are dropped and
shown as grey X marks, so you can see what the check threw away.

Runs only on this Mac (127.0.0.1). Photos are sent to Moondream's cloud to be
answered and are not saved anywhere.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from laser_eye.commands import parse
from laser_eye import zoom
from laser_eye.finders import make_finder

_finder = None


def finder():
    global _finder
    if _finder is None:
        _finder = make_finder("moondream")
    return _finder


def understand(text: str) -> dict:
    """Decide what to do with what was typed: point at things, count them, or just answer."""
    text = text.strip()
    if "," in text:  # "keys, phone, wallet" -> point at each
        return {"action": "find", "targets": [t.strip() for t in text.split(",") if t.strip()]}
    cmd = parse(text)
    if cmd.action != "unknown":
        return {"action": cmd.action, "targets": [cmd.target]}
    if "?" not in text and len(text.split()) <= 4:  # a bare name: "window", "red cup"
        return {"action": "find", "targets": [text]}
    return {"action": "ask", "targets": []}


def answer(image: np.ndarray, text: str, closer: bool = True) -> dict:
    plan = understand(text)
    targets = plan["targets"]
    t0 = time.perf_counter()
    grid, dropped = 1, {}
    if plan["action"] == "ask":
        reply, found = finder().query(image, text), {}
    elif closer:
        grid = zoom.auto_grid(image.shape[1], image.shape[0])
        candidates = finder().find(image, targets, grid=grid, keep_size=True)
        hits = zoom.look_closer(finder(), image, candidates)
        found = zoom.accepted(hits)
        for h in hits:
            if h.status == "rejected":
                dropped.setdefault(h.target, []).append([round(h.x), round(h.y), "; ".join(h.trail)])
    else:
        found = finder().find(image, targets)
    ms = (time.perf_counter() - t0) * 1000
    results = [{"target": t, "points": [[round(p[0]), round(p[1])] for p in found.get(t, [])],
                "dropped": dropped.get(t, [])} for t in targets]
    if plan["action"] != "ask":
        parts = [f"{len(r['points'])} {r['target']}" if r["points"] else f"no {r['target']}" for r in results]
        reply = ("Found " if plan["action"] == "find" else "Counted ") + ", ".join(parts)
        n = sum(len(r["dropped"]) for r in results)
        if n:
            reply += f"  ({n} dropped after a closer look)"
    how = "question" if plan["action"] == "ask" else (
        f"{grid}x{grid} tiles + look closer" if closer and grid > 1 else "look closer" if closer else "quick")
    return {"action": plan["action"], "results": results, "reply": reply, "ms": round(ms), "how": how,
            "size": [image.shape[1], image.shape[0]]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/ask":
            return self._send(404, b"not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            raw = base64.b64decode(req["image"].split(",", 1)[-1])
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not read that image")
            out = answer(image, req.get("text", ""), bool(req.get("closer", True)))
            print(f"  {req.get('text', '')!r} -> {out['reply']} ({out['ms']} ms)")
            self._send(200, json.dumps(out).encode(), "application/json")
        except Exception as e:
            print(f"  error: {e}")
            self._send(500, json.dumps({"error": str(e)}).encode(), "application/json")

    def log_message(self, *args):  # keep the terminal quiet
        pass


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laser Eye playground</title>
<style>
  :root { --bg:#111; --panel:#1b1b1b; --line:#333; --text:#eee; --dim:#999; --accent:#3ddc84; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.4 -apple-system, system-ui, sans-serif; background:var(--bg); color:var(--text); }
  header { padding:12px 16px; border-bottom:1px solid var(--line); display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  header b { font-size:17px; } header span, header label { color:var(--dim); } header label { cursor:pointer; }
  main { display:grid; grid-template-columns: 1fr 340px; gap:16px; padding:16px; height:calc(100vh - 52px); }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; height:auto; } }
  #stage { position:relative; background:var(--panel); border:2px dashed var(--line); border-radius:10px;
           display:flex; align-items:center; justify-content:center; overflow:hidden; min-height:300px; }
  #stage.drag { border-color: var(--accent); }
  #stage canvas { max-width:100%; max-height:100%; display:none; }
  #empty { color:var(--dim); text-align:center; padding:24px; }
  #side { display:flex; flex-direction:column; gap:12px; min-height:0; }
  form { display:flex; gap:8px; }
  input[type=text] { flex:1; padding:10px 12px; border-radius:8px; border:1px solid var(--line); background:var(--panel); color:var(--text); font-size:15px; }
  button { padding:10px 14px; border-radius:8px; border:0; background:var(--accent); color:#000; font-weight:600; cursor:pointer; }
  button.ghost { background:transparent; color:var(--text); border:1px solid var(--line); font-weight:400; }
  button:disabled { opacity:.5; cursor:wait; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; }
  .chips button { padding:5px 10px; font-size:13px; }
  #log { flex:1; overflow:auto; display:flex; flex-direction:column; gap:8px; min-height:120px; }
  .entry { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px 10px; cursor:pointer; }
  .entry.on { border-color: var(--accent); }
  .entry .q { color:var(--dim); font-size:13px; } .entry .a { margin-top:2px; white-space:pre-wrap; }
  .entry .t { color:var(--dim); font-size:12px; float:right; }
  .err { color:#ff6b6b; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; vertical-align:middle; }
</style></head>
<body>
<header><b>Laser Eye playground</b><span>Moondream · pick or drop a photo, then ask</span>
  <button class="ghost" id="pick">Choose photo…</button><input type="file" id="file" accept="image/*" hidden>
  <button class="ghost" id="clear">Clear dots</button>
  <label title="Big photos: search in tiles at full detail. Every dot: zoom in and search again; drop it if not found again."><input type="checkbox" id="closer" checked> Look closer (slower, fewer wrong dots)</label>
  <span id="meta"></span></header>
<main>
  <div id="stage"><div id="empty">Drop a photo here<br>or click <b>Choose photo…</b><br><br>You can also paste one (⌘V)</div><canvas id="cv"></canvas></div>
  <div id="side">
    <form id="f"><input type="text" id="q" placeholder="where are my car keys?" autocomplete="off"><button id="go">Ask</button></form>
    <div class="chips" id="chips"></div>
    <div id="log"></div>
  </div>
</main>
<script>
const COLORS = ["#3ddc84","#ffb300","#4fc3f7","#e040fb","#ff7043","#c6ff00","#ff4081","#80deea"];
const EXAMPLES = ["where are my car keys", "show me every bottle cap", "how many people", "window", "keys, phone, wallet", "what is on the table?"];
const $ = id => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");
let img = null, dataUrl = null, shown = null;

function load(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const r = new FileReader();
  r.onload = () => { dataUrl = r.result; const i = new Image(); i.onload = () => { img = i; $("log").innerHTML = ""; $("meta").textContent = `${file.name || "photo"} · ${i.naturalWidth}×${i.naturalHeight}`; draw(null); $("q").focus(); }; i.src = dataUrl; };
  r.readAsDataURL(file);
}
function draw(res) {
  shown = res;
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  cv.style.display = "block"; $("empty").style.display = "none";
  if (!res) return;
  const r = Math.max(6, cv.width / 300);
  res.results.forEach(t => (t.dropped || []).forEach(([x, y]) => {  // grey X: dropped after a closer look
    const s = r * 2.4; ctx.lineWidth = r * 0.6; ctx.strokeStyle = "rgba(200,200,200,.9)";
    ctx.beginPath(); ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s); ctx.moveTo(x - s, y + s); ctx.lineTo(x + s, y - s); ctx.stroke();
  }));
  res.results.forEach((t, k) => {
    const c = COLORS[k % COLORS.length];
    t.points.forEach(([x, y], i) => {
      ctx.lineWidth = r * 0.9; ctx.strokeStyle = "#000"; ctx.beginPath(); ctx.arc(x, y, r * 3, 0, 7); ctx.stroke();
      ctx.lineWidth = r * 0.5; ctx.strokeStyle = c; ctx.beginPath(); ctx.arc(x, y, r * 3, 0, 7); ctx.stroke();
      ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
      ctx.font = `bold ${Math.round(r * 2.6)}px system-ui`; ctx.lineWidth = r * 0.6; ctx.strokeStyle = "#000";
      const label = t.points.length > 1 ? `${t.target} ${i + 1}` : t.target;
      ctx.strokeText(label, x + r * 4, y - r * 2); ctx.fillText(label, x + r * 4, y - r * 2);
    });
  });
}
async function ask(text) {
  if (!text.trim()) return;
  if (!img) { alert("Choose a photo first"); return; }
  const el = document.createElement("div"); el.className = "entry";
  el.innerHTML = `<div class="q"></div><div class="a">thinking…</div>`; el.querySelector(".q").textContent = text;
  $("log").prepend(el);
  try {
    const resp = await fetch("/ask", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ image: dataUrl, text, closer: $("closer").checked }) });
    const out = await resp.json();
    if (out.error) throw new Error(out.error);
    const a = el.querySelector(".a"); a.textContent = "";
    out.results.forEach((t, k) => { const s = document.createElement("span"); s.className = "sw"; s.style.background = COLORS[k % COLORS.length]; a.append(s); });
    a.append(out.reply);
    const tm = document.createElement("span"); tm.className = "t"; tm.textContent = `${out.how} · ${(out.ms / 1000).toFixed(1)} s`; el.prepend(tm);
    const pick = () => { document.querySelectorAll(".entry").forEach(e => e.classList.remove("on")); el.classList.add("on"); draw(out); };
    el.onclick = pick; pick();
  } catch (e) { el.querySelector(".a").innerHTML = ""; el.querySelector(".a").className = "a err"; el.querySelector(".a").textContent = e.message; }
}
$("f").onsubmit = e => { e.preventDefault(); ask($("q").value); $("q").select(); };
$("pick").onclick = () => $("file").click();
$("file").onchange = e => load(e.target.files[0]);
$("clear").onclick = () => { if (img) { document.querySelectorAll(".entry").forEach(e => e.classList.remove("on")); draw(null); } };
const st = $("stage");
st.ondragover = e => { e.preventDefault(); st.classList.add("drag"); };
st.ondragleave = () => st.classList.remove("drag");
st.ondrop = e => { e.preventDefault(); st.classList.remove("drag"); load(e.dataTransfer.files[0]); };
st.onclick = () => { if (!img) $("file").click(); };
window.onpaste = e => { const f = [...e.clipboardData.files][0]; if (f) load(f); };
EXAMPLES.forEach(x => { const b = document.createElement("button"); b.className = "ghost"; b.textContent = x; b.onclick = () => { $("q").value = x; ask(x); }; $("chips").append(b); });
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    finder()  # fail early if the key or package is missing
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Laser Eye playground: http://localhost:{args.port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
