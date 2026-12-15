"""
Simple browser UI for the PathClear scripts.

Double-click ui.bat (or run `python ui.py`); it opens http://127.0.0.1:8765.
The buttons run select_images.py, pathclear_autolabel.py, split_images.py and
`docker compose up -d` (for CVAT), and show their output live. One at a time.

The CVAT password goes to the auto-labeler as an environment variable for that
run only; it is never written to disk or to the log.
"""
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
PORT = 8765
PYTHON = HERE / ".venv" / "Scripts" / "python.exe"
CVAT_URL = "http://localhost:8080"
FOLDERS = {name: HERE / name for name in ("pool", "inbox", "done", "split")}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}  # same as select_images.py (not imported: it loads torch)

# shortcut: the log grows for the whole session, fine for a few runs; cap it if the UI stays open for days.
state = {"running": None, "log": []}
lock = threading.Lock()


def count_images(folder, recursive):
    """recursive for done/split (subfolders); pool and inbox match the scripts, which read the top level only."""
    if not folder.exists():
        return 0
    files = folder.rglob("*") if recursive else folder.iterdir()
    return sum(1 for p in files if p.suffix.lower() in IMAGE_EXTS)


def cvat_up():
    try:
        urllib.request.urlopen(CVAT_URL + "/api/server/about", timeout=1)
    except urllib.error.HTTPError:
        return True  # CVAT answered, even if with an error
    except OSError:
        return False
    return True


def build_command(opts):
    """(label, argv, cwd) for a button press. Raises ValueError on bad input."""
    def num(key, default):
        value = int(opts.get(key) or default)
        if value < 1:
            raise ValueError(f"{key} must be at least 1")
        return str(value)

    py = [str(PYTHON), "-u"]
    action = opts.get("action")
    if action == "select":
        return "Pick best images", py + ["select_images.py", "--n", num("n", 100)], HERE
    if action == "split":
        ratios = [int(opts.get(k) or 0) for k in ("train", "test", "val")]
        if min(ratios) < 0 or sum(ratios) != 100:
            raise ValueError(f"Split percentages must add up to 100 (now {sum(ratios)}).")
        return "Split for training", py + ["split_images.py", "--n", num("n", 100),
                                           "--ratios", *map(str, ratios)], HERE
    if action == "autolabel":
        argv = py + ["pathclear_autolabel.py", "--per-task", num("per_task", 500),
                     "--job-size", num("job_size", 100)]
        if opts.get("fp16"):
            argv.append("--fp16")
        if opts.get("straighten") is False:
            argv.append("--no-straighten")
        return "Auto-label", argv, HERE
    if action == "cvat":
        return "Start CVAT", ["docker", "compose", "up", "-d"], HERE / "cvat"
    raise ValueError(f"unknown action: {action}")


def start(label, argv, cwd, env):
    def worker():
        try:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                state["log"].append(line.rstrip("\n"))
            code = proc.wait()
        except OSError as e:
            state["log"].append(f"Could not start: {e}")
            code = -1
        state["log"].append(f"=== {label} finished ({'OK' if code == 0 else f'error, exit code {code}'}) ===")
        state["running"] = None

    state["running"] = label
    state["log"].append(f"=== {label} started ===")
    threading.Thread(target=worker, daemon=True).start()


def allowed(headers):
    """Only this page may drive the server: blocks other sites and DNS rebinding."""
    return headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not allowed(self.headers):
            return self.reply(403, {"error": "forbidden"})
        url = urlparse(self.path)
        if url.path == "/":
            return self.reply(200, PAGE, "text/html; charset=utf-8")
        if url.path == "/state":
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            return self.reply(200, {
                "running": state["running"],
                "log": state["log"][since:],
                "next": len(state["log"]),
                "counts": {k: count_images(v, k in ("done", "split")) for k, v in FOLDERS.items()},
                "cvat": cvat_up(),
            })
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        # JSON content type forces a CORS preflight, which other sites can't pass.
        if not allowed(self.headers) or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, {"error": "forbidden"})
        try:
            opts = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self.reply(400, {"error": "bad request"})

        if self.path == "/open":
            folder = FOLDERS.get(opts.get("folder"))
            if folder is None:
                return self.reply(400, {"error": "unknown folder"})
            folder.mkdir(exist_ok=True)
            os.startfile(folder)
            return self.reply(200, {})

        if self.path != "/run":
            return self.reply(404, {"error": "not found"})
        try:
            label, argv, cwd = build_command(opts)
        except ValueError as e:
            return self.reply(400, {"error": str(e)})
        if argv[0] == str(PYTHON) and not PYTHON.exists():
            return self.reply(400, {"error": f"{PYTHON} not found. Create the .venv first (setup guide step 6.5)."})

        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if opts.get("action") == "autolabel":
            env["CVAT_USER"] = opts.get("user") or env.get("CVAT_USER", "")
            env["CVAT_PASS"] = opts.get("password") or env.get("CVAT_PASS", "")
            if not (env["CVAT_USER"] and env["CVAT_PASS"]):
                return self.reply(400, {"error": "Enter your CVAT username and password."})
        with lock:
            if state["running"]:
                return self.reply(409, {"error": f"Wait: '{state['running']}' is still running."})
            start(label, argv, cwd, env)
        self.reply(200, {})

    def log_message(self, *args):
        pass  # keep the console quiet; output shows in the page


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PathClear AutoLabel</title>
<style>
  body { font: 15px system-ui, sans-serif; max-width: 860px; margin: 24px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  section { border: 1px solid #ddd; border-radius: 8px; padding: 12px 16px; margin: 12px 0; }
  h2 { font-size: 16px; margin: 0 0 8px; }
  .hint { color: #666; font-size: 13px; margin: 4px 0 8px; }
  label { margin-right: 12px; }
  input[type=number] { width: 70px; }
  input[type=range] { width: 300px; vertical-align: middle; }
  details { margin: 6px 0; }
  input[type=text], input[type=password] { width: 160px; }
  button { padding: 6px 12px; margin: 4px 6px 4px 0; cursor: pointer; }
  button.main { background: #1a73e8; color: #fff; border: 1px solid #1a73e8; border-radius: 4px; }
  button:disabled { opacity: .5; cursor: default; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #c33; margin-right: 6px; }
  .dot.up { background: #2a2; }
  #status { font-weight: 600; margin: 8px 0; }
  pre { background: #111; color: #ddd; padding: 10px; height: 320px; overflow: auto; font-size: 12px; white-space: pre-wrap; }
</style></head><body>
<h1>PathClear AutoLabel</h1>
<p class="hint">Go through the steps in order. Output from each step shows at the bottom.</p>

<section><h2>1. Start CVAT</h2>
  <p><span id="cvatdot" class="dot"></span><span id="cvattext">checking...</span></p>
  <p class="hint">Open Docker Desktop first. If CVAT still shows as stopped, click Start CVAT and wait 1-2 minutes.</p>
  <button data-run="cvat">Start CVAT</button>
  <a href="http://localhost:8080" target="_blank"><button>Open CVAT</button></a>
</section>

<section><h2>2. Put images in the inbox</h2>
  <p>pool: <b id="c-pool">-</b> images &nbsp; inbox: <b id="c-inbox">-</b> images</p>
  <p class="hint">Either paste frames straight into <b>inbox</b>, or paste many frames into <b>pool</b> and let it pick the sharpest, most varied ones.</p>
  <button data-open="inbox">Open inbox folder</button>
  <button data-open="pool">Open pool folder</button>
  <p><b>How many to pick from the pool:</b></p>
  <div data-picker="sel">
    <input type="range" id="sel-range" min="1" value="100">
    <input type="number" id="sel-n" min="1" value="100">
    <button data-pct="25">25%</button><button data-pct="50">50%</button><button data-pct="80">80%</button><button data-pct="100">All</button>
    <div class="hint" id="sel-of"></div>
  </div>
  <button class="main" data-run="select">Pick best from pool &rarr; inbox</button>
</section>

<section><h2>3. Auto-label</h2>
  <p class="hint">Uploads the inbox images to CVAT with Mask2Former labels, then moves them to <b>done</b>. Your password is used for this run only and not saved.</p>
  <label>CVAT username <input type="text" id="user" autocomplete="username"></label>
  <label>Password <input type="password" id="password" autocomplete="current-password"></label><br>
  <label>Images per task <input type="number" id="per_task" value="500" min="1"></label>
  <label>Images per job <input type="number" id="job_size" value="100" min="1"></label>
  <details><summary class="hint">What are tasks and jobs?</summary>
    <p class="hint"><b>Task</b> = one upload batch in CVAT, named autolabel-date-01, -02, ...
    If the inbox has more images than "images per task", they are split over several tasks.<br>
    <b>Job</b> = one person's share of a task to review. CVAT cuts each task into jobs of
    "images per job" images, and each job can be assigned to a different teammate.<br>
    Example: 230 images, 500 per task, 100 per job &rarr; 1 task with 3 jobs (100 + 100 + 30).
    With 4 reviewers, set images per job so you get about 4 jobs.</p>
  </details>
  <div class="hint" id="plan"></div>
  <label><input type="checkbox" id="fp16"> Half precision (if GPU runs out of memory)</label><br>
  <label><input type="checkbox" id="straighten" checked> Straight edges for sidewalk, road and crosswalk</label><br>
  <button class="main" data-run="autolabel">Run auto-label</button>
</section>

<section><h2>4. Review in CVAT</h2>
  <p>done: <b id="c-done">-</b> images</p>
  <p class="hint">In CVAT open Projects &rarr; PathClear and correct every image (stairs, uneven pavement, jeepneys, riders).</p>
  <a href="http://localhost:8080/projects" target="_blank"><button>Open CVAT projects</button></a>
  <button data-open="done">Open done folder</button>
</section>

<section><h2>Extra: split images for training</h2>
  <p>split: <b id="c-split">-</b> images</p>
  <p class="hint">Picks the best images from <b>pool</b> and copies them into split\\training / testing / validation. Does not touch the inbox.</p>
  <p><b>How many to pick from the pool:</b></p>
  <div data-picker="split">
    <input type="range" id="split-range" min="1" value="100">
    <input type="number" id="split-n" min="1" value="100">
    <button data-pct="25">25%</button><button data-pct="50">50%</button><button data-pct="80">80%</button><button data-pct="100">All</button>
    <div class="hint" id="split-of"></div>
  </div>
  <p><b>Split percentages:</b>
    <label>training <input type="number" id="train" value="60" min="0" max="100">%</label>
    <label>testing <input type="number" id="test" value="30" min="0" max="100">%</label>
    <label>validation <input type="number" id="val" value="10" min="0" max="100">%</label></p>
  <div class="hint" id="split-plan"></div>
  <button class="main" data-run="split">Split pool</button>
  <button data-open="split">Open split folder</button>
</section>

<div id="status">Idle</div>
<pre id="log"></pre>

<script>
const $ = id => document.getElementById(id);
let since = 0, counts = {pool: 0, inbox: 0};

// How many to pick: 1..pool size, kept in step between slider, box and % buttons.
const pickN = p => Math.max(1, Math.min(+$(p + '-n').value || 1, counts.pool || 1));
for (const p of ['sel', 'split']) {
  $(p + '-range').oninput = () => $(p + '-n').value = $(p + '-range').value;
  $(p + '-n').oninput = () => $(p + '-range').value = $(p + '-n').value;
  document.querySelectorAll(`[data-picker="${p}"] [data-pct]`).forEach(b => b.onclick = () => {
    $(p + '-n').value = $(p + '-range').value = Math.max(1, Math.round(counts.pool * b.dataset.pct / 100));
    refresh();
  });
}

function refresh() {
  const pool = counts.pool;
  for (const p of ['sel', 'split']) {
    $(p + '-range').max = Math.max(pool, 1);
    const n = pickN(p);
    $(p + '-of').textContent = pool ? `${n} of ${pool} images in pool (${Math.round(100 * n / pool)}%)`
                                    : 'The pool is empty. Paste images into the pool folder first.';
  }
  // Same rounding as split() in split_images.py: last part takes the leftover.
  const r = ['train', 'test', 'val'].map(k => +$(k).value || 0), sum = r[0] + r[1] + r[2];
  const n = pool ? pickN('split') : 0, a = Math.round(n * r[0] / 100), b = Math.round(n * r[1] / 100);
  $('split-plan').textContent = sum !== 100 ? `Percentages add up to ${sum}%. They must add up to 100%.`
    : `About ${a} training / ${b} testing / ${n - a - b} validation images.`;
  const inbox = counts.inbox, pt = +$('per_task').value || 500, js = +$('job_size').value || 100;
  let tasks = 0, jobs = 0;
  for (let left = inbox; left > 0; left -= pt) { tasks++; jobs += Math.ceil(Math.min(left, pt) / js); }
  $('plan').textContent = inbox ? `With ${inbox} images in the inbox now: ${tasks} task(s), ${jobs} job(s) to review.`
                                : 'The inbox is empty.';
}
document.querySelectorAll('input').forEach(i => i.addEventListener('input', refresh));

async function post(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) alert((await r.json()).error);
}

const OPTS = {
  select: () => ({n: pickN('sel')}),
  split: () => ({n: pickN('split'), train: $('train').value, test: $('test').value, val: $('val').value}),
  cvat: () => ({}),
  autolabel: () => ({user: $('user').value, password: $('password').value, per_task: $('per_task').value,
                     job_size: $('job_size').value, fp16: $('fp16').checked,
                     straighten: $('straighten').checked}),
};
document.querySelectorAll('[data-run]').forEach(b =>
  b.onclick = () => post('/run', {action: b.dataset.run, ...OPTS[b.dataset.run]()}));
document.querySelectorAll('[data-open]').forEach(b =>
  b.onclick = () => post('/open', {folder: b.dataset.open}));

async function poll() {
  try {
    const s = await (await fetch('/state?since=' + since)).json();
    since = s.next;
    if (s.log.length) {
      const log = $('log');
      log.textContent += s.log.join('\\n') + '\\n';
      log.scrollTop = log.scrollHeight;
    }
    for (const k in s.counts) $('c-' + k).textContent = s.counts[k];
    counts = s.counts;
    refresh();
    $('cvatdot').className = 'dot' + (s.cvat ? ' up' : '');
    $('cvattext').textContent = s.cvat ? 'CVAT is running' : 'CVAT is not running';
    $('status').textContent = s.running ? 'Running: ' + s.running + '...' : 'Idle';
    document.querySelectorAll('[data-run]').forEach(b => b.disabled = !!s.running);
  } catch (e) {
    $('status').textContent = 'Lost connection to the UI server. Is the ui.bat window still open?';
  }
  setTimeout(poll, 1000);
}
poll();
</script>
</body></html>
"""


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"The UI is already running. Opening http://127.0.0.1:{PORT}")
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return
    print(f"PathClear UI at http://127.0.0.1:{PORT}  (keep this window open; close it to stop)")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
