"""Development-only validation: load real models, fill their context, and compare
RAS predictions with what RAS observes. Not part of the shipped monitor.

RAS is both the planner (ras llm --json: need, verdict) and the meter
(ras proc --json --watch 0.5: in_use, available, wired, pressure, swap, per-process footprint).
See VALIDATION.md for the method and results. This script loads models on purpose:
run it only when you mean to, with the Ollama server's log redirected to OLLAMA_LOG.

    OLLAMA_NUM_PARALLEL=1 ollama serve > /tmp/ollama.log 2>&1 &
    lms server start
    OLLAMA_LOG=/tmp/ollama.log python3 validation/llm_fit.py ollama qwen2.5-coder:7b 4096 16384
    python3 validation/llm_fit.py lmstudio deepseek/deepseek-r1-0528-qwen3-8b 8192 --ras-name DeepSeek-R1
    python3 validation/llm_fit.py ollama qwen2.5-coder:7b 16384 --conversations 4
"""
import json, os, subprocess, threading, time, statistics, urllib.request, glob, sys, argparse

RAS = os.environ.get("RAS", os.path.expanduser("~/.local/bin/ras"))
OLLAMA_LOG = os.environ.get("OLLAMA_LOG", "/tmp/ollama.log")
LMS = [os.path.expanduser("~/.lmstudio/bin/lms")]
CLEAN_ENV = {k: v for k, v in os.environ.items() if k not in ("NODE_OPTIONS", "BUN_OPTIONS")}
GIB = 1 << 30


def corpus():
    """Filler text: this repository's own docs and sources (no network, no generated data)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parts = []
    for pattern in ["*.md", "src/**/*.rs", "archive/**/*.swift", "archive/**/*.md"]:
        for p in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):
            parts.append(open(p, encoding="utf-8", errors="replace").read())
    return "\n".join(parts)


TEXT = corpus()


def text(chars, offset=0):
    """`chars` characters starting `offset` characters into the corpus; distinct offsets share no prefix."""
    out = TEXT[offset:] + "\n" + TEXT
    while len(out) < chars:
        out += "\n" + TEXT
    return out[:int(chars)]


class Meter:
    """Background `ras proc --json --watch 0.5` stream."""

    def __init__(self):
        self.samples = []
        self.proc = subprocess.Popen([RAS, "proc", "--json", "--watch", "0.5"], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                j = json.loads(line)
            except ValueError:
                continue
            m = j["metrics"]
            v = lambda k: m[k]["value"]
            rows = {(r["pid"], r["name"]): r["footprint"] for r in j.get("process", {}).get("rows", [])}
            self.samples.append(dict(t=time.time(), in_use=v("in_use"), available=v("available"), wired=v("wired"),
                                     file_cache=v("file_cache"), compressor=v("compressor"),
                                     pressure=v("pressure"), swap=v("swap_used") or 0, procs=rows))

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s["t"] <= t1]

    def stop(self):
        self.proc.terminate()


def median(samples, key):
    return statistics.median(s[key] for s in samples)


def wait_quiet(meter, seconds):
    t0 = time.time()
    time.sleep(seconds)
    return meter.window(t0, time.time())


def prediction(match, ctx, kv="f16"):
    j = json.loads(subprocess.run([RAS, "llm", "--json", "--ctx", str(ctx), "--kv", kv], capture_output=True,
                                  text=True, check=True).stdout)
    for m in j["models"]:
        if match(m):
            return m, j["capacity"]
    raise LookupError("model not found by ras llm")


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_prompt_cache():
    """Bytes llama-server reports holding in its RAM prompt cache right now."""
    size = 0
    for line in open(OLLAMA_LOG, errors="replace").read().splitlines()[-400:]:
        if "cache state:" in line:
            size = float(line.split("prompts,", 1)[1].split("MiB", 1)[0]) * (1 << 20)
    return size


def ollama_buffers():
    """Last llama.cpp buffer report in the supervised Ollama service log (MiB)."""
    log = open(OLLAMA_LOG, errors="replace").read().splitlines()[-400:]
    out = {}
    for line in log:
        for key, label in [("cpu_mapped", "CPU_Mapped model buffer size"), ("gpu_mapped", "MTL0_Mapped model buffer size"),
                           ("kv", "KV buffer size"), ("compute_gpu", "MTL0 compute buffer size"),
                           ("compute_cpu", "CPU compute buffer size")]:
            if label in line:
                value = float(line.rsplit("=", 1)[1].split()[0])
                # A new load starts a new report.
                if key == "cpu_mapped":
                    out = {}
                out[key] = out.get(key, 0) + value if key == "kv" else value
    return out


class Ollama:
    def __init__(self, name):
        self.name = name

    def resident_cache(self):
        """File pages of the loaded GGUFs that Metal does not map (wire): resident, but counted as cache.

        Per model of the latest llama-server launch: max(0, file size − MTL0_Mapped). CPU_Mapped alone
        would double count tied embeddings that are also mapped for the GPU (Gemma 4)."""
        lines = open(OLLAMA_LOG, errors="replace").read().splitlines()
        start = max(i for i, l in enumerate(lines) if "starting llama-server" in l)
        total, file_mib = 0.0, None
        for line in lines[start:]:
            if "print_info: file size" in line:
                value, unit = line.split("=", 1)[1].split()[:2]
                file_mib = float(value) * (1024 if unit == "GiB" else 1)
            elif "MTL0_Mapped model buffer size" in line and file_mib is not None:
                total += max(0.0, file_mib - float(line.rsplit("=", 1)[1].split()[0]))
                file_mib = None
        return total * (1 << 20)

    def complete(self, prompt, ctx, n=16):
        r = post("http://127.0.0.1:11434/api/generate", dict(
            model=self.name, prompt=prompt, raw=True, stream=False, keep_alive="10m",
            options=dict(num_ctx=ctx, num_predict=n, temperature=0)))
        return r["prompt_eval_count"]

    def unload(self):
        post("http://127.0.0.1:11434/api/generate", dict(model=self.name, keep_alive=0))


class LMStudio:
    def __init__(self, key):
        self.key = key
        self.loaded = None

    def resident_cache(self):
        # MLX copies weights into Metal buffers; file pages left in cache are not needed afterwards.
        return 0

    def load(self, ctx):
        subprocess.run(LMS + ["unload", "--all"], env=CLEAN_ENV, capture_output=True)
        out = subprocess.run(LMS + ["load", "-c", str(ctx), "--gpu", "max", "--parallel", "1", "--identifier",
                                    "rastest", "-y", self.key], env=CLEAN_ENV, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(out.stderr[-500:] + out.stdout[-500:])
        self.loaded = ctx

    def estimate(self, ctx):
        out = subprocess.run(LMS + ["load", "--estimate-only", "-c", str(ctx), "--gpu", "max", "--parallel", "1",
                                    "-y", self.key], env=CLEAN_ENV, capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Estimated Total Memory:"):
                return line.split(":", 1)[1].strip()
        return None

    def complete(self, prompt, ctx, n=16):
        r = post("http://127.0.0.1:1234/v1/completions", dict(
            model="rastest", prompt=prompt, max_tokens=n, temperature=0, stream=False))
        return r["usage"]["prompt_tokens"]

    def unload(self):
        subprocess.run(LMS + ["unload", "--all"], env=CLEAN_ENV, capture_output=True)


def run(meter, engine, match, ctx, fill=0.92, kv="f16", settle=4):
    """One test: baseline → load + fill → loaded steady state → unload → recovery."""
    pred, cap = prediction(match, ctx, kv)
    result = dict(model=pred["name"], ctx=ctx, kv=kv, predicted_low=pred["need"]["low"],
                  predicted_high=pred["need"]["high"], predicted_kv=pred["need"]["kv"], verdict=pred["verdict"],
                  headroom=cap["headroom"], tight=cap["tight"])
    # One test cannot accumulate prompt-cache growth, so gate on the load-time
    # high estimate against what RAS says is obtainable without swap.
    if pred["need"]["high"] > cap["tight"]:
        result["skipped"] = f"RAS: high {pred['need']['high'] / GIB:.2f} GiB exceeds {cap['tight'] / GIB:.2f}"
        return result
    base = wait_quiet(meter, settle)
    if any(s["pressure"] != "normal" for s in base):
        result["skipped"] = "pressure not normal before load"
        return result
    t_load = time.time()
    swap0 = median(base, "swap")
    stop = threading.Event()

    def watchdog():
        # Abort if the test pushes the Mac into pressure or swap.
        while not stop.wait(0.5):
            s = meter.samples[-1]
            if s["pressure"] != "normal" or s["swap"] - swap0 > 512 << 20:
                result["aborted"] = f"pressure {s['pressure']}, swap +{(s['swap'] - swap0) >> 20} MiB"
                engine.unload()
                return

    threading.Thread(target=watchdog, daemon=True).start()
    if isinstance(engine, LMStudio):
        result["lmstudio_estimate"] = engine.estimate(ctx)
        engine.load(ctx)
    # Calibrate characters per token on a short prompt, then fill the context.
    probe_chars = 6000
    probe_tokens = engine.complete(text(probe_chars), ctx, n=1)
    chars = probe_chars / probe_tokens * ctx * fill
    t_fill = time.time()
    result["prompt_tokens"] = engine.complete(text(chars), ctx)
    t_done = time.time()
    result["fill_s"] = round(t_done - t_fill, 1)
    loaded = wait_quiet(meter, settle)
    during = meter.window(t_load, time.time())
    stop.set()
    engine.unload()
    time.sleep(3)
    after = wait_quiet(meter, settle)
    base_in_use = (median(base, "in_use") + median(after, "in_use")) / 2
    cache = engine.resident_cache()
    if isinstance(engine, Ollama):
        result["llama_cpp_mib"] = ollama_buffers()
        result["prompt_cache"] = ollama_prompt_cache()
    result["predicted_sustained"] = pred["need"]["sustained"]
    result.update(
        mapped_cache=cache,
        demand=median(loaded, "in_use") - base_in_use + cache,
        demand_peak=max(s["in_use"] for s in during) - base_in_use + cache,
        observed=median(loaded, "in_use") - base_in_use,
        observed_peak=max(s["in_use"] for s in during) - base_in_use,
        drift=median(after, "in_use") - median(base, "in_use"),
        d_wired=median(loaded, "wired") - median(base, "wired"),
        d_file_cache=median(loaded, "file_cache") - median(base, "file_cache"),
        d_available=median(loaded, "available") - median(base, "available"),
        d_compressor=median(loaded, "compressor") - median(base, "compressor"),
        pressure=sorted({s["pressure"] for s in during}),
        swap_growth=max(s["swap"] for s in during) - median(base, "swap"),
    )
    # The process that grew most while loaded is the runner.
    b, l = base[-1]["procs"], loaded[-1]["procs"]
    growth = sorted(((l[k] - b.get(k, 0), k) for k in l), reverse=True)[:2]
    result["runner"] = [(k[1], k[0], g) for g, k in growth]
    return result


def run_growth(meter, engine, match, ctx, conversations=4, fill=0.9, settle=4):
    """Several unrelated full-context prompts in a row: does memory keep growing after the first?"""
    pred, _ = prediction(match, ctx)
    base = wait_quiet(meter, settle)
    b0 = median(base, "in_use")
    if isinstance(engine, LMStudio):
        engine.load(ctx)
    probe = engine.complete(text(6000), ctx, n=1)
    chars = 6000 / probe * ctx * fill
    steps = []
    for i in range(conversations):
        t0 = time.time()
        tokens = engine.complete(text(chars, offset=(i + 1) * 7919), ctx)
        loaded = wait_quiet(meter, settle)
        peak = max(s["in_use"] for s in meter.window(t0, time.time()))
        steps.append(dict(tokens=tokens, in_use=median(loaded, "in_use") - b0, peak=peak - b0,
                          swap=loaded[-1]["swap"], pressure=loaded[-1]["pressure"]))
        if loaded[-1]["pressure"] != "normal":
            break
    engine.unload()
    time.sleep(3)
    after = wait_quiet(meter, settle)
    return dict(model=pred["name"], ctx=ctx, predicted_high=pred["need"]["high"], steps=steps,
                drift=median(after, "in_use") - b0, mapped_cache=engine.resident_cache())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("engine", choices=["ollama", "lmstudio"])
    p.add_argument("model", help="Ollama name or LM Studio model key")
    p.add_argument("contexts", type=int, nargs="+")
    p.add_argument("--ras-name", help="prefix of the model's name in `ras llm` (default: model)")
    p.add_argument("--conversations", type=int, help="growth test: unrelated full prompts in a row")
    a = p.parse_args()
    name = a.ras_name or a.model
    match = lambda m: m["name"].startswith(name)
    engine = Ollama(a.model) if a.engine == "ollama" else LMStudio(a.model)
    meter = Meter()
    time.sleep(3)
    try:
        for ctx in a.contexts:
            if a.conversations:
                print(json.dumps(run_growth(meter, engine, match, ctx, a.conversations)), flush=True)
            else:
                r = run(meter, engine, match, ctx)
                print(fmt(r), flush=True)
                print(json.dumps({k: v for k, v in r.items() if k != "runner"}), flush=True)
    finally:
        meter.stop()


def fmt(r):
    g = lambda n: f"{n / GIB:.2f}"
    if "skipped" in r:
        return f"{r['model']} @{r['ctx']}: skipped ({r['skipped']})"
    # The probe request's saved state sits in llama-server's prompt cache: that is
    # growth, compared against `sustained`; the rest is compared against `high`.
    saved = r.get("prompt_cache", 0)
    safe = r["demand_peak"] - saved <= r["predicted_high"] and r["demand_peak"] <= r["predicted_sustained"]
    tight = r["demand_peak"] - saved >= r["predicted_low"]
    return (f"{r['model']} @{r['ctx']} ({r['prompt_tokens']} tok in {r['fill_s']}s): predicted {g(r['predicted_low'])}–"
            f"{g(r['predicted_high'])} (KV {g(r['predicted_kv'] or 0)}), demand {g(r['demand'])} peak "
            f"{g(r['demand_peak'])} (prompt cache {g(saved)}) [{'SAFE' if safe else 'UNDER-PREDICTED'}{'' if tight else ', below low'}]"
            f"{' ABORTED ' + r['aborted'] if 'aborted' in r else ''} | Δin_use {g(r['observed'])} + mapped cache "
            f"{g(r['mapped_cache'])} | Δwired {g(r['d_wired'])} Δcache "
            f"{g(r['d_file_cache'])} Δavail {g(r['d_available'])} Δcomp {g(r['d_compressor'])} drift {g(r['drift'])} "
            f"| pressure {r['pressure']} swap+{g(r['swap_growth'])} | LMS est {r.get('lmstudio_estimate')} | runner "
            f"{[(n, p, g(x)) for n, p, x in r['runner']]}")


if __name__ == "__main__":
    sys.exit(main())
