"""A small web page for trying Laser Eye on any photo.

    python -m tools.playground          # then open http://localhost:8765

Pick or drop a photo, type a request, see the dots. Requests are understood the
same way as the live box ("where are my keys", "show me every cap", "how many
bottles"). A short name on its own ("window") is pointed at directly; any other
question ("what is on the table?") gets a written answer from Moondream.

Teach mode ("teach it my things"): drag a box around one of your things, give it
a name, save. Teach every copy in that photo (both phones, every battery). From
then on that name is searched for by look-alike matching on this Mac (see
laser_eye/things.py) instead of by Moondream, and matches show as boxes with a
similarity score. Taught examples are saved in data/things/ (git-ignored).

"Look closer" searches big photos in tiles at full detail, then zooms in on every
Moondream dot and searches again; dots not found again are dropped and shown as
grey X marks, so you can see what the check threw away.

Runs only on this Mac (127.0.0.1). For untaught names, photos are sent to
Moondream's cloud to be answered; they are saved only when you teach something.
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
from laser_eye.things import ThingFinder

_finder = None
_things = ThingFinder()  # models load on first teach / search


def finder():
    global _finder
    if _finder is None:
        _finder = make_finder("moondream")
    return _finder


def decode(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read that image")
    return image


def thing_list() -> list[dict]:
    out = []
    for n in _things.store.names():
        ex = _things.store.examples(n)
        thumb = cv2.imread(ex[-1]["path"])
        s = 64 / max(thumb.shape[:2])
        ok, jpg = cv2.imencode(".jpg", cv2.resize(thumb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        out.append({"name": n, "examples": len(ex), "thumb": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()})
    return out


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
    grid, dropped, found, taught = 1, {}, {}, {}
    if plan["action"] != "ask":  # your taught things are matched locally; other names go to Moondream
        for t in targets:
            name = _things.store.find_name(t)
            if name:
                taught[t] = name
    others = [t for t in targets if t not in taught]
    if taught:
        res = _things.find(image, sorted(set(taught.values())))
        for t, name in taught.items():
            r = res[name]
            found[t] = [(*h.xy, h.score) for h in r["hits"]]
            taught[t] = {"name": name, "cutoff": r.get("cutoff"),
                         "boxes": [[*map(round, h.box), round(h.score, 2)] for h in r["hits"]],
                         "near": [[*map(round, h.box), round(h.score, 2), h.note] for h in r["near"]]}
    if plan["action"] == "ask":
        reply = finder().query(image, text)
    elif others and closer:
        grid = zoom.auto_grid(image.shape[1], image.shape[0])
        candidates = finder().find(image, others, grid=grid, keep_size=True)
        hits = zoom.look_closer(finder(), image, candidates)
        found.update(zoom.accepted(hits))
        for h in hits:
            if h.status == "rejected":
                dropped.setdefault(h.target, []).append([round(h.x), round(h.y), "; ".join(h.trail)])
    elif others:
        found.update(finder().find(image, others))
    ms = (time.perf_counter() - t0) * 1000
    results = [{"target": t, "points": [[round(p[0]), round(p[1])] for p in found.get(t, [])],
                "dropped": dropped.get(t, []), **({"taught": taught[t]} if t in taught else {})} for t in targets]
    if plan["action"] != "ask":
        def say(r):
            if not r["points"]:
                return f"no {r['target']}"
            s = f"{len(r['points'])} {r['target']}"
            if "taught" in r:
                s += " (" + ", ".join(f"{b[4]:.2f}" for b in r["taught"]["boxes"]) + ")"
            return s
        reply = ("Found " if plan["action"] == "find" else "Counted ") + ", ".join(say(r) for r in results)
        n = sum(len(r["dropped"]) for r in results)
        if n:
            reply += f"  ({n} dropped after a closer look)"
        for r in results:
            if "taught" in r and r["taught"]["near"]:
                reply += f"\n{r['target']}, closest misses: " + "; ".join(
                    f"{b[4]:.2f} {b[5]}" for b in r["taught"]["near"])
    parts = []
    if taught:
        parts.append("taught match" + (" · photo cached" if _things.timing.get("cached") else
                                       f" · {_things.timing.get('boxes', 0)} boxes"))
    if plan["action"] == "ask":
        parts.append("question")
    elif others:
        parts.append(f"{grid}x{grid} tiles + look closer" if closer and grid > 1 else "look closer" if closer else "quick")
    return {"action": plan["action"], "results": results, "reply": reply, "ms": round(ms), "how": " + ".join(parts),
            "size": [image.shape[1], image.shape[0]]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/things":
            self._json({"things": thing_list()})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/ask":
                out = answer(decode(req["image"]), req.get("text", ""), bool(req.get("closer", True)))
                print(f"  {req.get('text', '')!r} -> {out['reply']} ({out['ms']} ms)")
            elif self.path == "/teach":
                name = req["name"].strip()
                if not name:
                    raise ValueError("Give the thing a name")
                t0 = time.perf_counter()
                out = _things.teach(decode(req["image"]), [float(v) for v in req["box"]], name)
                out.update(things=thing_list(), ms=round((time.perf_counter() - t0) * 1000))
                print(f"  taught {name!r}: {out['examples']} example(s) ({out['ms']} ms)")
            elif self.path == "/forget":
                _things.store.forget(req["name"])
                out = {"things": thing_list()}
                print(f"  forgot {req['name']!r}")
            else:
                return self._send(404, b"not found", "text/plain")
            self._json(out)
        except Exception as e:
            print(f"  error: {e}")
            self._json({"error": str(e)}, 500)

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
  button.on { background:#ffb300; color:#000; border-color:#ffb300; font-weight:600; }
  #teachbox { display:none; flex-direction:column; gap:6px; background:var(--panel); border:1px solid #ffb300; border-radius:8px; padding:10px; }
  #teachbox .hint { color:var(--dim); font-size:13px; }
  #mything { display:none; } #mything .lbl { color:var(--dim); font-size:13px; margin-bottom:4px; }
  .thing { display:inline-flex; align-items:center; gap:6px; padding:3px 6px 3px 3px; border:1px solid var(--line); border-radius:8px; background:var(--panel); cursor:pointer; font-size:13px; }
  .thing img { width:32px; height:32px; object-fit:cover; border-radius:5px; }
  .thing .x { color:var(--dim); padding:0 4px; } .thing .x:hover { color:#ff6b6b; }
  canvas.teaching { cursor:crosshair; touch-action:none; }
</style></head>
<body>
<header><b>Laser Eye playground</b><span>pick or drop a photo, then ask · teach it your things</span>
  <button class="ghost" id="pick">Choose photo…</button><input type="file" id="file" accept="image/*" hidden>
  <button class="ghost" id="teach" title="Drag a box around one of your things and name it">Teach</button>
  <button class="ghost" id="clear">Clear dots</button>
  <label title="Big photos: search in tiles at full detail. Every dot: zoom in and search again; drop it if not found again."><input type="checkbox" id="closer" checked> Look closer (slower, fewer wrong dots)</label>
  <span id="meta"></span></header>
<main>
  <div id="stage"><div id="empty">Drop a photo here<br>or click <b>Choose photo…</b><br><br>You can also paste one (⌘V)</div><canvas id="cv"></canvas></div>
  <div id="side">
    <form id="f"><input type="text" id="q" placeholder="where are my car keys?" autocomplete="off"><button id="go">Ask</button></form>
    <form id="teachbox"><b>Teach mode</b>
      <div class="hint" id="thint">Drag a box tightly around one of your things, name it, Save. Teach <b>every</b> copy in this photo (both phones, every battery): anything left untaught here is learned as "not my thing".</div>
      <div style="display:flex; gap:8px"><input type="text" id="tname" list="tnames" placeholder="name, e.g. car keys" autocomplete="off"><datalist id="tnames"></datalist><button id="tsave">Save</button></div>
    </form>
    <div id="mything"><div class="lbl">My things (click to find)</div><div class="chips" id="things"></div></div>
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
let teaching = false, drag = null, box = null, taughtHere = [];

function load(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const r = new FileReader();
  r.onload = () => { dataUrl = r.result; const i = new Image(); i.onload = () => { img = i; box = null; taughtHere = []; $("log").innerHTML = ""; $("meta").textContent = `${file.name || "photo"} · ${i.naturalWidth}×${i.naturalHeight}`; draw(null); $("q").focus(); }; i.src = dataUrl; };
  r.readAsDataURL(file);
}
function rect(b, color, width, dash, label) {
  const r = Math.max(6, cv.width / 300);
  ctx.setLineDash(dash ? [r * 2, r * 1.5] : []);
  ctx.lineWidth = width + r * 0.5; ctx.strokeStyle = "#000"; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  ctx.lineWidth = width; ctx.strokeStyle = color; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  ctx.setLineDash([]);
  if (label) {
    ctx.font = `bold ${Math.round(r * 2.4)}px system-ui`; ctx.lineWidth = r * 0.6; ctx.strokeStyle = "#000"; ctx.fillStyle = color;
    const y = b[1] > r * 4 ? b[1] - r : b[3] + r * 3;
    ctx.strokeText(label, b[0], y); ctx.fillText(label, b[0], y);
  }
}
function draw(res) {
  shown = res;
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  cv.style.display = "block"; $("empty").style.display = "none";
  const r = Math.max(6, cv.width / 300);
  if (teaching) {
    taughtHere.forEach(t => rect(t.box, "#bbb", r * 0.5, false, t.name));
    if (box) rect(box, "#ffb300", r * 0.7, true, "new");
  }
  if (!res) return;
  res.results.forEach((t, k) => {  // taught things: boxes with similarity scores; dashed grey = closest misses
    if (!t.taught) return;
    const c = COLORS[k % COLORS.length];
    t.taught.near.forEach(b => rect(b, "rgba(190,190,190,.9)", r * 0.35, true, b[4].toFixed(2)));
    t.taught.boxes.forEach(b => rect(b, c, r * 0.7, false, `${t.target} ${b[4].toFixed(2)}`));
  });
  res.results.forEach(t => (t.dropped || []).forEach(([x, y]) => {  // grey X: dropped after a closer look
    const s = r * 2.4; ctx.lineWidth = r * 0.6; ctx.strokeStyle = "rgba(200,200,200,.9)";
    ctx.beginPath(); ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s); ctx.moveTo(x - s, y + s); ctx.lineTo(x + s, y - s); ctx.stroke();
  }));
  res.results.forEach((t, k) => {
    if (t.taught) return;  // drawn as boxes above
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
// ---- teach mode: drag a box (mouse or finger), name it, save
const redraw = () => { if (img) draw(shown); };
function toImg(e) { const b = cv.getBoundingClientRect(); return [(e.clientX - b.left) * cv.width / b.width, (e.clientY - b.top) * cv.height / b.height]; }
$("teach").onclick = () => {
  teaching = !teaching; box = null;
  $("teach").classList.toggle("on", teaching); cv.classList.toggle("teaching", teaching);
  $("teachbox").style.display = teaching ? "flex" : "none";
  redraw();
};
cv.onpointerdown = e => { if (!teaching || !img) return; e.preventDefault(); cv.setPointerCapture(e.pointerId); const p = toImg(e); drag = p; box = [p[0], p[1], p[0], p[1]]; redraw(); };
cv.onpointermove = e => { if (!drag) return; const p = toImg(e); box = [Math.min(drag[0], p[0]), Math.min(drag[1], p[1]), Math.max(drag[0], p[0]), Math.max(drag[1], p[1])]; redraw(); };
cv.onpointerup = () => { if (!drag) return; drag = null; if (box[2] - box[0] < 6 || box[3] - box[1] < 6) box = null; else $("tname").focus(); redraw(); };
$("teachbox").onsubmit = async e => {
  e.preventDefault();
  const name = $("tname").value.trim();
  if (!box) { $("thint").textContent = "First drag a box around the thing on the photo."; return; }
  if (!name) { $("tname").focus(); return; }
  $("tsave").disabled = true; $("thint").textContent = "Learning… (the first time loads the models: up to a minute)";
  try {
    const resp = await fetch("/teach", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ image: dataUrl, box: box.map(Math.round), name }) });
    const out = await resp.json();
    if (out.error) throw new Error(out.error);
    taughtHere.push({ box, name: out.name }); box = null;
    $("thint").textContent = `Saved "${out.name}": ${out.examples} example(s) so far (${(out.ms / 1000).toFixed(1)} s). Box any other ${out.name} in this photo too, or the next thing.`;
    showThings(out.things); redraw();
  } catch (err) { $("thint").textContent = "Error: " + err.message; }
  finally { $("tsave").disabled = false; }
};
function showThings(list) {
  $("things").innerHTML = ""; $("tnames").innerHTML = "";
  $("mything").style.display = list.length ? "block" : "none";
  list.forEach(t => {
    const el = document.createElement("span"); el.className = "thing"; el.title = `${t.examples} example(s). Click to find.`;
    el.innerHTML = `<img src="${t.thumb}"><span></span><span class="x" title="Forget this thing">×</span>`;
    el.children[1].textContent = `${t.name} · ${t.examples}`;
    el.onclick = () => { $("q").value = t.name; ask(t.name); };
    el.querySelector(".x").onclick = async ev => {
      ev.stopPropagation();
      if (!confirm(`Forget "${t.name}"? Its ${t.examples} example(s) will be deleted.`)) return;
      const out = await (await fetch("/forget", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ name: t.name }) })).json();
      showThings(out.things || []);
    };
    $("things").append(el);
    const o = document.createElement("option"); o.value = t.name; $("tnames").append(o);
  });
}
fetch("/things").then(r => r.json()).then(o => showThings(o.things || []));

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
    try:
        finder()  # warn early if the key or package is missing
    except Exception as e:
        print(f"Moondream not available ({e}). Teaching and taught things still work.")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Laser Eye playground: http://localhost:{args.port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
