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
import json, os, re, subprocess, threading, time, statistics, urllib.request, urllib.error, glob, sys, argparse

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
            v = lambda k: m.get(k, {}).get("value")
            rows = {(r["pid"], r["name"]): r["footprint"] for r in j.get("process", {}).get("rows", [])}
            sample = {k: v(k) for k in VM_FIELDS}
            sample.update(t=time.time(), pressure=v("pressure"), swap=v("swap_used") or 0, procs=rows)
            self.samples.append(sample)

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s["t"] <= t1]

    def dump(self, path, t0, t1, base_in_use):
        """Raw VM time series of one test (no process names), for threshold analysis."""
        with open(path, "w") as f:
            for s in self.window(t0, t1):
                row = {k: v for k, v in s.items() if k != "procs"}
                row["demand"] = s["in_use"] - base_in_use
                f.write(json.dumps(row) + "\n")

    def stop(self):
        self.proc.terminate()


# Metrics recorded per sample; pressure_input is XNU's AVAILABLE_NON_COMPRESSED_MEMORY
# (active + inactive + free + speculative), which drives pressure levels and swap.
VM_FIELDS = ("in_use", "available", "wired", "file_cache", "file_backed", "anonymous", "compressor",
             "logical_compressed", "active", "inactive", "mach_free", "speculative", "purgeable",
             "pressure_input", "compressions", "decompressions", "swapins", "swapouts", "pageouts")
RUNS = os.environ.get("RAS_RUNS", "/tmp/ras-runs")


class Guard:
    """Unloads the model when a limit is crossed, checked every 0.25 s.

    Ordinary tests stop at any pressure above normal or 512 MiB of new swap. Edge tests
    (--edge) observe compression, warning pressure and swap onset on purpose: they stop
    only at critical pressure or `swap_limit` bytes of new swap."""

    def __init__(self, meter, engine, edge=False, swap_limit=1 << 30):
        self.meter, self.engine, self.edge, self.swap_limit = meter, engine, edge, swap_limit
        self.swap0 = meter.samples[-1]["swap"]
        self.tripped = None
        self.done = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def reason(self, s):
        swap = s["swap"] - self.swap0
        if self.edge:
            if s["pressure"] == "critical" or swap > self.swap_limit:
                return f"pressure {s['pressure']}, swap +{swap >> 20} MiB"
        elif s["pressure"] != "normal" or swap > 512 << 20:
            return f"pressure {s['pressure']}, swap +{swap >> 20} MiB"
        return None

    def _watch(self):
        while not self.done.wait(0.25):
            why = self.reason(self.meter.samples[-1])
            if why:
                self.tripped = why
                self.engine.unload()
                return

    def stop(self):
        self.done.set()


def onsets(samples, base):
    """Demand (rise in in-use) at the first sample of each memory-pressure event, plus that sample's VM state."""
    b = {k: median(base, k) for k in ("in_use", "logical_compressed", "swap")}
    events = {
        # 128 MiB more data in the compressor than before the load: idle pages are being compressed.
        "compression": lambda s: s["logical_compressed"] - b["logical_compressed"] > 128 << 20,
        "warning": lambda s: s["pressure"] in ("warning", "critical"),
        "critical": lambda s: s["pressure"] == "critical",
        "swap": lambda s: s["swap"] > b["swap"] or (s["swapouts"] or 0) > 0,
    }
    out = {}
    for name, hit in events.items():
        s = next((s for s in samples if hit(s)), None)
        if s:
            out[name] = dict(demand=s["in_use"] - b["in_use"], pressure_input=s["pressure_input"],
                             compressor=s["compressor"], file_cache=s["file_cache"], free=s["mach_free"],
                             wired=s["wired"])
    return out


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


class TooLong(Exception):
    """The server rejected a prompt longer than its context; `tokens` is the prompt's length."""

    def __init__(self, tokens):
        self.tokens = tokens


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        # llama-server's count; LM Studio nests llama-server's JSON error inside a string.
        tokens = re.search(r'n_prompt_tokens\\?"\s*:\s*(\d+)', detail)
        if tokens:
            raise TooLong(int(tokens.group(1))) from None
        # LM Studio's MLX engine rejects an over-long prompt without its length.
        if "greater than the context length" in detail:
            raise TooLong(None) from None
        raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from None


def fill_context(engine, ctx, fill, offset=0):
    """Send ≈ fill × ctx tokens of corpus text; returns the prompt token count the server reported.

    Characters per token vary across the corpus (prose vs code), so a too-long prompt is shrunk by
    the server's own count and resent. llama-server rejects an over-long prompt with its exact
    length before processing it, so LM Studio's GGUF engine is calibrated that way: a probe prompt
    would leave its own context checkpoints in the slot. Other engines use a short probe."""
    chars = None
    if isinstance(engine, LMStudio):
        try:
            engine.complete(text(ctx * 8, offset), ctx, n=1)
        except TooLong as e:
            if e.tokens:
                chars = ctx * 8 / e.tokens * ctx * fill
    if chars is None:
        probe = engine.complete(text(6000, offset), ctx, n=1)
        chars = 6000 / probe * ctx * fill
    for _ in range(8):
        try:
            tokens = engine.complete(text(chars, offset), ctx)
        except TooLong as e:
            chars *= ctx * fill / e.tokens if e.tokens else 0.95
            continue
        # Ollama does not reject an over-long prompt: it keeps about half of the
        # context. Treat a fill far below the target as too long.
        if isinstance(engine, Ollama) and tokens < 0.75 * ctx * fill:
            chars *= 0.95
            continue
        return tokens
    raise RuntimeError("could not fit the prompt to the context")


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
    def __init__(self, key, parallel=None):
        self.key = key
        self.parallel = [] if parallel is None else ["--parallel", str(parallel)]
        self.loaded = None

    def resident_cache(self):
        # MLX copies weights into Metal buffers; file pages left in cache are not needed afterwards.
        return 0

    def load(self, ctx):
        subprocess.run(LMS + ["unload", "--all"], env=CLEAN_ENV, capture_output=True)
        out = subprocess.run(LMS + ["load", "-c", str(ctx), "--gpu", "max", *self.parallel, "--identifier",
                                    "rastest", "-y", self.key], env=CLEAN_ENV, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(out.stderr[-500:] + out.stdout[-500:])
        self.loaded = ctx

    def settings(self):
        """llama-server flags LM Studio chose for a GGUF load (none for MLX). Harness-only: RAS never reads arguments."""
        ps = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
        for line in ps.splitlines():
            if "/llama-server " in line and "--model" in line:
                flags = line.split()
                keep = ("--ctx-size", "--batch-size", "--ubatch-size", "--cache-type-k", "--cache-type-v", "--flash-attn",
                        "--ctx-checkpoints", "--cache-ram", "--load-mode", "--parallel")
                return {f: flags[i + 1] for i, f in enumerate(flags[:-1]) if f in keep}
        return None

    def estimate(self, ctx):
        out = subprocess.run(LMS + ["load", "--estimate-only", "-c", str(ctx), "--gpu", "max", *self.parallel,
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


def gate(pred, cap, edge):
    """Why a test must not run, or None. Ordinary tests need the load-time high estimate below
    the demand at which RAS forecasts memory pressure; edge tests only need the low estimate
    within the machine limit, since they exist to watch compression and swap begin."""
    if edge:
        need, limit = pred["need"]["low"], cap["machine"]
    else:
        need, limit = pred["need"]["high"], cap["onsets"]["warning_at"] or float("inf")
    if need > limit:
        return f"RAS: {'low' if edge else 'high'} {need / GIB:.2f} GiB exceeds {limit / GIB:.2f}"
    return None


# Fraction of the context each test fills: as full as the runtime accepts while leaving
# room for the 16 generated tokens. Runtimes reject longer prompts, so fill_context shrinks
# by the server's own token count.
FILL = 0.98


def run(meter, engine, match, ctx, fill=FILL, kv="f16", settle=4, edge=False, swap_limit=1 << 30):
    """One test: baseline → load + fill → loaded steady state → unload → recovery."""
    pred, cap = prediction(match, ctx, kv)
    result = dict(model=pred["name"], ctx=ctx, kv=kv, predicted_low=pred["need"]["low"],
                  predicted_high=pred["need"]["high"], predicted_kv=pred["need"]["kv"], verdict=pred["verdict"],
                  forecast=pred["forecast"], predicted_onsets=cap["onsets"])
    result["skipped"] = gate(pred, cap, edge)
    if result["skipped"]:
        return result
    del result["skipped"]
    base = wait_quiet(meter, settle)
    if any(s["pressure"] != "normal" for s in base):
        result["skipped"] = "pressure not normal before load"
        return result
    t_load = time.time()
    guard = Guard(meter, engine, edge, swap_limit)
    if isinstance(engine, LMStudio):
        result["lmstudio_estimate"] = engine.estimate(ctx)
        engine.load(ctx)
        result["settings"] = engine.settings()
    t_fill = time.time()
    try:
        result["prompt_tokens"] = fill_context(engine, ctx, fill)
    except (RuntimeError, OSError) as e:
        if not guard.tripped:
            raise
        result["prompt_tokens"] = f"stopped: {e}"[:200]
    t_done = time.time()
    result["fill_s"] = round(t_done - t_fill, 1)
    loaded = wait_quiet(meter, settle)
    during = meter.window(t_load, time.time())
    guard.stop()
    if guard.tripped:
        result["aborted"] = guard.tripped
    engine.unload()
    time.sleep(3)
    after = wait_quiet(meter, settle)
    base_in_use = (median(base, "in_use") + median(after, "in_use")) / 2
    os.makedirs(RUNS, exist_ok=True)
    result["samples"] = os.path.join(RUNS, f"{int(t_load)}-{pred['name'][:40]}-{ctx}.jsonl")
    meter.dump(result["samples"], base[0]["t"], time.time(), base_in_use)
    result["onsets"] = onsets(during, base)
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


def run_growth(meter, engine, match, ctx, steps=4, fill=FILL, settle=4, kv="f16", turns=False, edge=False,
               swap_limit=1 << 30):
    """Does memory keep growing after the first prompt?

    turns=False: `steps` unrelated full-context prompts in a row (new conversations).
    turns=True: one conversation whose prompt grows by ctx × fill / steps tokens per turn,
    keeping its prefix, the way a chat resends its history."""
    pred, cap = prediction(match, ctx, kv)
    out = dict(model=pred["name"], ctx=ctx, mode="turns" if turns else "conversations",
               predicted_high=pred["need"]["high"], predicted_sustained=pred["need"]["sustained"],
               forecast=pred["forecast"], predicted_onsets=cap["onsets"])
    why = gate(pred, cap, edge)
    if why:
        return dict(out, skipped=why)
    base = wait_quiet(meter, settle)
    b0 = median(base, "in_use")
    t_start = time.time()
    guard = Guard(meter, engine, edge, swap_limit)
    if isinstance(engine, LMStudio):
        engine.load(ctx)
        out["settings"] = engine.settings()
    rows = []
    for i in range(steps):
        t0 = time.time()
        try:
            if turns:
                tokens = fill_context(engine, ctx, fill * (i + 1) / steps, offset=7919)
            else:
                tokens = fill_context(engine, ctx, fill, offset=(i + 1) * 7919)
        except (RuntimeError, OSError) as e:
            if not guard.tripped:
                raise
            tokens = f"stopped: {e}"[:200]
        loaded = wait_quiet(meter, settle)
        peak = max(s["in_use"] for s in meter.window(t0, time.time()))
        rows.append(dict(tokens=tokens, in_use=median(loaded, "in_use") - b0, peak=peak - b0,
                         compressor=loaded[-1]["compressor"], pressure_input=loaded[-1]["pressure_input"],
                         swap=loaded[-1]["swap"], pressure=loaded[-1]["pressure"]))
        if guard.tripped or (not edge and loaded[-1]["pressure"] != "normal"):
            break
    guard.stop()
    during = meter.window(t_start, time.time())
    engine.unload()
    time.sleep(3)
    after = wait_quiet(meter, settle)
    base_in_use = (b0 + median(after, "in_use")) / 2
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{int(t_start)}-{pred['name'][:40]}-{ctx}-{out['mode']}.jsonl")
    meter.dump(path, base[0]["t"], time.time(), base_in_use)
    return dict(out, steps=rows, aborted=guard.tripped, drift=median(after, "in_use") - b0,
                onsets=onsets(during, base), samples=path, mapped_cache=engine.resident_cache())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("engine", choices=["ollama", "lmstudio"])
    p.add_argument("model", help="Ollama name or LM Studio model key")
    p.add_argument("contexts", type=int, nargs="+")
    p.add_argument("--ras-name", help="prefix of the model's name in `ras llm` (default: model)")
    p.add_argument("--conversations", type=int, help="growth test: unrelated full prompts in a row")
    p.add_argument("--turns", type=int, help="growth test: one conversation growing over this many turns")
    p.add_argument("--kv", default="f16", help="KV type RAS predicts with; for Ollama, start the server with the "
                                               "matching OLLAMA_KV_CACHE_TYPE (and OLLAMA_FLASH_ATTENTION=1)")
    p.add_argument("--parallel", type=int, help="LM Studio slots (default: LM Studio's own default)")
    p.add_argument("--edge", action="store_true", help="observe compression, warning pressure and swap onset: "
                                                       "stop only at critical pressure or --swap-limit")
    p.add_argument("--swap-limit", type=float, default=1.0, help="edge tests: GiB of new swap that stops the test")
    a = p.parse_args()
    name = a.ras_name or a.model
    match = lambda m: m["name"].startswith(name)
    engine = Ollama(a.model) if a.engine == "ollama" else LMStudio(a.model, a.parallel)
    meter = Meter()
    time.sleep(3)
    limits = dict(edge=a.edge, swap_limit=int(a.swap_limit * GIB))
    try:
        for ctx in a.contexts:
            if a.conversations or a.turns:
                print(json.dumps(run_growth(meter, engine, match, ctx, a.turns or a.conversations, kv=a.kv,
                                            turns=bool(a.turns), **limits)), flush=True)
            else:
                r = run(meter, engine, match, ctx, kv=a.kv, **limits)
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
