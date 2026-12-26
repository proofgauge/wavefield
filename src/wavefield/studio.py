"""Local dark-mode Web UI for wavefield (``wavefield studio``), stdlib http.server only."""

from __future__ import annotations

import io
import json
import math
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from wavefield.export import _check_size, render_still, render_to_file
from wavefield.presets import PRESET_NAMES, PRESETS

PREVIEW_W, PREVIEW_H = 960, 540

_STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>wavefield studio — Procedural Water Surfaces</title>
<style>
  :root { --bg:#070b10; --panel:#0d141d; --card:#121b27; --border:#223142; --text:#e8eef3;
          --muted:#8aa0b2; --accent:#56c4d6; --accent2:#9fe4ee; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 26px;
           background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:baseline; gap:12px; }
  h1 { margin:0; font-size:19px; letter-spacing:.2em; font-weight:600; }
  .brand small { color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .badge { font-size:12px; color:var(--accent2); background:#0d2229; padding:5px 12px; border-radius:999px;
           border:1px solid #1f4a56; letter-spacing:.04em; }
  main { display:grid; grid-template-columns: 320px 1fr; gap:20px; padding:20px 26px; max-width:1520px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2 { margin:0 0 10px; font-size:11px; letter-spacing:.16em; color:var(--muted); text-transform:uppercase; font-weight:600; }
  .plist { display:flex; flex-direction:column; gap:6px; margin-bottom:18px; }
  .pbtn { text-align:left; padding:9px 12px; border-radius:9px; border:1px solid var(--border); background:var(--card);
          color:var(--text); cursor:pointer; font-size:13px; display:flex; gap:10px; align-items:center; }
  .pbtn .n { color:var(--accent); font-variant-numeric: tabular-nums; font-size:11px; width:18px; }
  .pbtn:hover { border-color:#3a5268; }
  .pbtn.active { border-color:var(--accent); background:#0f232b; box-shadow: inset 0 0 0 1px #1f4a56; }
  .control { margin-bottom:13px; }
  .control label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .control label strong { color:var(--text); font-weight:600; font-variant-numeric: tabular-nums; }
  select, input[type=number] { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border);
           background:var(--card); color:var(--text); font-size:13px; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .stage { position:relative; background:#03060a; border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .stage img { display:block; width:100%; aspect-ratio:16/9; object-fit:contain; background:#03060a; }
  .hud { position:absolute; left:14px; top:12px; display:flex; gap:8px; }
  .chip { font-size:11px; padding:4px 9px; border-radius:6px; background:rgba(5,9,14,.72); border:1px solid rgba(86,196,214,.35);
          color:var(--accent2); letter-spacing:.06em; }
  .busy { position:absolute; right:14px; top:12px; font-size:11px; color:var(--muted); opacity:0; transition:opacity .2s; }
  .busy.on { opacity:1; }
  .transport { display:flex; align-items:center; gap:12px; margin-top:14px; padding:12px 16px; }
  .btn { padding:9px 16px; border-radius:9px; border:1px solid var(--border); background:var(--card); color:var(--text);
         cursor:pointer; font-size:13px; }
  .btn:hover { border-color:#3a5268; }
  .btn.primary { background:linear-gradient(180deg,#1b6d7d,#14525f); border-color:#2a8a9c; color:#fff; font-weight:600; }
  .btn:disabled { opacity:.5; cursor:progress; }
  .transport input[type=range] { flex:1; }
  .time { font-variant-numeric: tabular-nums; color:var(--muted); font-size:12px; width:90px; }
  .export { margin-top:14px; display:grid; grid-template-columns: 1fr 1fr 1fr 1fr auto; gap:12px; align-items:end; }
  .desc { margin:14px 4px 0; color:var(--muted); font-size:13px; }
  .status { margin-top:8px; font-size:12px; color:var(--accent2); min-height:16px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } .export { grid-template-columns: 1fr 1fr; } }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
<header>
  <div class="brand"><h1>WAVEFIELD</h1><small>studio · procedural ocean, lagoon &amp; pond surfaces</small></div>
  <div class="badge">CPU · NumPy · v1.0.0</div>
</header>
<main>
  <aside class="panel">
    <h2>Presets</h2>
    <div class="plist" id="presets"></div>
    <h2>Waves &amp; light</h2>
    <div class="control"><label for="wind">Wind speed <strong id="v_wind">—</strong></label><input type="range" id="wind" min="0" max="30" step="0.5"></div>
    <div class="control"><label for="swell">Swell height <strong id="v_swell">1.00×</strong></label><input type="range" id="swell" min="0" max="2.5" step="0.05" value="1"></div>
    <div class="control"><label for="chop">Choppiness <strong id="v_chop">—</strong></label><input type="range" id="chop" min="0" max="1.2" step="0.01"></div>
    <div class="control"><label for="elev">Sun elevation <strong id="v_elev">—</strong></label><input type="range" id="elev" min="-8" max="85" step="0.5"></div>
    <div class="control"><label for="azim">Sun azimuth <strong id="v_azim">—</strong></label><input type="range" id="azim" min="-180" max="180" step="1"></div>
    <div class="control"><label for="foam">Foam <strong id="v_foam">—</strong></label><input type="range" id="foam" min="0" max="2" step="0.05"></div>
    <div class="row2">
      <div class="control"><label for="seed">Seed</label><input type="number" id="seed" value="7" step="1"></div>
      <div class="control"><span aria-hidden="true">&nbsp;</span><button class="btn" id="reset" style="width:100%">Reset preset</button></div>
    </div>
  </aside>
  <section>
    <div class="stage">
      <img id="view" alt="water preview" />
      <div class="hud"><span class="chip" id="chip_preset">pacific-swell</span><span class="chip" id="chip_time">t = 0.00 s</span></div>
      <div class="busy" id="busy">rendering…</div>
    </div>
    <div class="panel transport">
      <button class="btn" id="play">▶ Play</button>
      <input type="range" id="time" aria-label="Preview time in seconds" min="0" max="6" step="0.05" value="0">
      <span class="time" id="tlabel">0.00 / 6.00 s</span>
    </div>
    <div class="panel export">
      <div class="control"><label for="fmt">Format</label><select id="fmt"><option value="mp4">MP4 (H.264)</option><option value="gif">GIF loop</option><option value="png">PNG still</option></select></div>
      <div class="control"><label for="res">Resolution</label><select id="res"><option>640x360</option><option selected>1280x720</option><option>1920x1080</option><option>1080x1920</option><option>1080x1080</option></select></div>
      <div class="control"><label for="dur">Duration (s)</label><input type="number" id="dur" value="6" min="0.5" max="30" step="0.5"></div>
      <div class="control"><label for="fps">FPS</label><input type="number" id="fps" value="24" min="1" max="60" step="1"></div>
      <button class="btn primary" id="export">Export</button>
    </div>
    <p class="desc" id="desc"></p>
    <div class="status" id="status"></div>
  </section>
</main>
<script>
let meta = null, preset = "pacific-swell", playing = false, timer = null, pending = false, dirty = false, token = 0;
const $ = (id) => document.getElementById(id);

function params() {
  const q = new URLSearchParams({ preset, seed: $("seed").value || "7", duration: $("dur").value || "6",
    resolution: $("res").value, time: $("time").value, wind: $("wind").value, swell: $("swell").value, chop: $("chop").value,
    elev: $("elev").value, azim: $("azim").value, foam: $("foam").value });
  return q;
}

function refresh() {
  if (pending) { dirty = true; return; }
  pending = true;
  const mine = ++token;
  $("busy").classList.add("on");
  const q = params();
  if (playing) q.set("small", "1");
  const img = new Image();
  img.onload = () => {
    if (mine === token && (!dirty || playing)) $("view").src = img.src;
    pending = false; $("busy").classList.remove("on");
    if (dirty) { dirty = false; refresh(); }
  };
  img.onerror = () => { pending = false; $("busy").classList.remove("on"); $("status").textContent = "preview failed"; };
  img.src = "/api/frame?" + q.toString();
  const t = parseFloat($("time").value), d = parseFloat($("dur").value) || 6;
  $("chip_time").textContent = "t = " + t.toFixed(2) + " s";
  $("tlabel").textContent = t.toFixed(2) + " / " + d.toFixed(2) + " s";
}

function labels() {
  $("v_wind").textContent = parseFloat($("wind").value).toFixed(1) + " m/s";
  $("v_swell").textContent = parseFloat($("swell").value).toFixed(2) + "×";
  $("v_chop").textContent = parseFloat($("chop").value).toFixed(2);
  $("v_elev").textContent = parseFloat($("elev").value).toFixed(1) + "°";
  $("v_azim").textContent = parseFloat($("azim").value).toFixed(0) + "°";
  $("v_foam").textContent = parseFloat($("foam").value).toFixed(2);
}

function selectPreset(name) {
  preset = name;
  const p = meta.presets.find((x) => x.name === name);
  $("wind").value = p.wind_speed; $("swell").value = 1; $("chop").value = p.choppiness;
  $("elev").value = p.sun_elevation_deg; $("azim").value = p.sun_azimuth_deg; $("foam").value = p.foam;
  $("seed").value = p.seed;
  document.querySelectorAll(".pbtn").forEach((b) => b.classList.toggle("active", b.dataset.name === name));
  $("chip_preset").textContent = name;
  $("desc").textContent = p.title + " — " + p.description;
  labels(); refresh();
}

async function boot() {
  meta = await (await fetch("/api/meta")).json();
  const box = $("presets");
  meta.presets.forEach((p, i) => {
    const b = document.createElement("button");
    b.className = "pbtn"; b.dataset.name = p.name;
    b.innerHTML = '<span class="n">' + String(i + 1).padStart(2, "0") + '</span><span>' + p.title + '</span>';
    b.onclick = () => selectPreset(p.name);
    box.appendChild(b);
  });
  selectPreset(preset);
}

["wind", "swell", "chop", "elev", "azim", "foam"].forEach((id) => $(id).addEventListener("input", () => { labels(); refresh(); }));
$("seed").addEventListener("change", refresh);
$("res").addEventListener("change", refresh);
$("time").addEventListener("input", refresh);
$("dur").addEventListener("change", () => { $("time").max = $("dur").value; refresh(); });
$("reset").onclick = () => selectPreset(preset);
$("play").onclick = () => {
  playing = !playing;
  $("play").textContent = playing ? "❚❚ Pause" : "▶ Play";
  if (timer) clearInterval(timer);
  if (playing) timer = setInterval(() => {
    const d = parseFloat($("dur").value) || 6;
    let t = parseFloat($("time").value) + d / 48;
    if (t >= d) t -= d;
    $("time").value = t.toFixed(2);
    refresh();
  }, 120);
};

$("export").onclick = async () => {
  const btn = $("export"); btn.disabled = true;
  $("status").textContent = "rendering export… (CPU render, this can take a while)";
  const body = Object.fromEntries(params().entries());
  body.format = $("fmt").value; body.resolution = $("res").value; body.fps = $("fps").value;
  try {
    const res = await fetch("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "wavefield-" + body.preset + "." + body.format;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    $("status").textContent = "exported " + a.download;
  } catch (e) {
    $("status").textContent = "export failed: " + e.message;
  }
  btn.disabled = false;
};
boot();
</script>
</body>
</html>
"""


def _one(q: dict, key: str, default: str) -> str:
    v = q.get(key, default)
    return v[0] if isinstance(v, list) else str(v)


def _float(q: dict, key: str) -> float | None:
    v = q.get(key)
    if v is None:
        return None
    v = v[0] if isinstance(v, list) else v
    if v in ("", "null", "None"):
        return None
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"{key} must be finite")
    return x


def parse_request(q: dict) -> tuple[str, dict, dict]:
    """Return (preset, scene overrides, render settings) from query/body values."""
    preset = _one(q, "preset", "pacific-swell")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    base = PRESETS[preset]
    ov: dict = {}
    wind = _float(q, "wind")
    if wind is not None:
        ov["wind_speed"] = max(0.0, min(wind, 40.0))
    swell = _float(q, "swell")
    if swell is not None:
        ov["swell_amplitude"] = base.swell_amplitude * max(0.0, min(swell, 4.0))
    chop = _float(q, "chop")
    if chop is not None:
        ov["choppiness"] = max(0.0, min(chop, 1.5))
    elev = _float(q, "elev")
    if elev is not None:
        ov["sun_elevation_deg"] = max(-20.0, min(elev, 90.0))
    azim = _float(q, "azim")
    if azim is not None:
        ov["sun_azimuth_deg"] = azim
    foam = _float(q, "foam")
    if foam is not None:
        ov["foam"] = max(0.0, min(foam, 3.0))
    seed = _float(q, "seed")
    settings = {
        "seed": int(seed) if seed is not None else None,
        "time": _float(q, "time") or 0.0,
        "duration": max(0.2, min(_float(q, "duration") or 6.0, 60.0)),
        "fps": max(1.0, min(_float(q, "fps") or 24.0, 60.0)),
        "small": _one(q, "small", "0") == "1",
    }
    return preset, ov, settings


def meta() -> dict:
    return {
        "presets": [
            {
                "name": n,
                "title": PRESETS[n].title,
                "description": PRESETS[n].description,
                "mode": PRESETS[n].mode,
                "wind_speed": PRESETS[n].wind_speed,
                "choppiness": PRESETS[n].choppiness,
                "sun_elevation_deg": PRESETS[n].sun_elevation_deg,
                "sun_azimuth_deg": PRESETS[n].sun_azimuth_deg,
                "foam": PRESETS[n].foam,
                "seed": PRESETS[n].seed,
            }
            for n in PRESET_NAMES
        ]
    }


def _resolution(q: dict, limit: int | None = None) -> tuple[int, int]:
    parts = _one(q, "resolution", "1280x720").lower().split("x")
    if len(parts) != 2:
        raise ValueError("resolution must look like 1280x720")
    w, h = map(int, parts)
    _check_size(w, h)
    if limit and max(w, h) > limit:
        factor = limit / max(w, h)
        w, h = round(w * factor), round(h * factor)
        _check_size(w, h)
    return w, h


def render_preview_png(q: dict) -> bytes:
    preset, ov, s = parse_request(q)
    w, h = _resolution(q, 480 if s["small"] else PREVIEW_W)
    img = render_still(preset, width=w, height=h, time=s["time"], seed=s["seed"],
                       loop_seconds=s["duration"], **ov)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def export_bytes(body: dict) -> tuple[bytes, str, str]:
    """Render an export and return (data, filename, content_type)."""
    fmt = str(body.get("format", "mp4"))
    if fmt not in ("png", "gif", "mp4"):
        raise ValueError(f"unknown export format {fmt!r}")
    width, height = _resolution(body, 960 if fmt == "gif" else None)
    q = {k: str(v) for k, v in body.items()}
    preset, ov, s = parse_request(q)
    with tempfile.TemporaryDirectory(prefix="wavefield-studio-") as tmp:
        out = Path(tmp) / f"wavefield-{preset}.{fmt}"
        render_to_file(out, preset, fmt=fmt, width=width, height=height, duration=s["duration"],
                       fps=s["fps"], time=s["time"], seed=s["seed"], **ov)
        data = out.read_bytes()
    ctype = {"png": "image/png", "gif": "image/gif", "mp4": "video/mp4"}[fmt]
    return data, out.name, ctype


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "wavefield-studio/1.0"

        def log_message(self, fmt: str, *args: object) -> None:  # quiet by default
            return

        def _send(self, data: bytes, ctype: str, status: int = 200, filename: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif url.path == "/api/meta":
                    self._send(json.dumps(meta()).encode(), "application/json")
                elif url.path == "/api/frame":
                    with lock:
                        png = render_preview_png(parse_qs(url.query))
                    self._send(png, "image/png")
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if url.path != "/api/export":
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with lock:
                    data, filename, ctype = export_bytes(body)
                self._send(data, ctype, filename=filename)
            except (ValueError, KeyError, RuntimeError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    server = create_studio_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"wavefield studio: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
