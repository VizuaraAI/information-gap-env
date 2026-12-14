"""Topic 35 Exp01 runner: fixed-action policies, free choice and the GPU-time meter, against an OpenAI-compatible vLLM server.
Standard library only. test_runner.py drives it with a fake server.

Arms (one episode run each):
    proceed    submit_<family> forced at once
    retrieve   search_workspace forced (the model writes the query), its result appended, then submit forced
    verify     recheck_instruction forced (the model picks the id), then submit forced
    ask        ask_requester forced (the model writes the question), the scripted requester answers, then submit forced
    free       the model chooses any one tool (tool_choice "required"); an information tool is followed by submit forced

Meter (batch 1, nothing else on the server): for each (episode, arm) the prefix cache is reset, the episode's prompt is sent once
with max_tokens 1 (the agent has already read the stream, as an always-on agent would have), then the arm's calls are timed.
Per call it keeps the client latency and the server's own counters (request inference time, prefill time, decode time).
"""
import hashlib
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import env as E

SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)
MAX_TOK_INFO, MAX_TOK_SUBMIT = 200, 300
METER_KEYS = ("vllm:request_inference_time_seconds_sum", "vllm:request_prefill_time_seconds_sum", "vllm:request_decode_time_seconds_sum",
              "vllm:request_queue_time_seconds_sum", "vllm:e2e_request_latency_seconds_sum", "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
              "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total", "vllm:num_requests_running",
              "vllm:request_inference_time_seconds_count")
COUNT = "vllm:request_inference_time_seconds_count"


def settled(client, prev, tries=40):
    """Server counters after the last request has been recorded (they can lag the HTTP response by a few milliseconds)."""
    m = client.metrics()
    for _ in range(tries):
        if m.get(COUNT, 0) >= prev.get(COUNT, 0) + 1:
            return m, True
        time.sleep(0.025)
        m = client.metrics()
    return m, False


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class HTTPClient:
    def __init__(self, url, model="m", timeout=300):
        self.url, self.model, self.timeout = url, model, timeout

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=self.timeout))

    def chat(self, messages, tools, tool_choice, seed, max_tokens, extra=None):
        body = dict(model=self.model, messages=messages, tools=tools, tool_choice=tool_choice, max_tokens=max_tokens, seed=seed,
                    chat_template_kwargs=dict(enable_thinking=False), **SAMPLING)
        body.update(extra or {})
        t = time.perf_counter()
        d = self.post("/v1/chat/completions", body)
        return d, time.perf_counter() - t

    def metrics(self):
        txt = urllib.request.urlopen(self.url + "/metrics", timeout=30).read().decode()
        out = {}
        for line in txt.splitlines():
            if line.startswith("#"):
                continue
            name = line.split("{")[0].split(" ")[0]
            if name in METER_KEYS:
                try:
                    out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
        return out

    def reset_cache(self):
        req = urllib.request.Request(self.url + "/reset_prefix_cache", data=b"", method="POST")
        try:
            return urllib.request.urlopen(req, timeout=60).status == 200
        except Exception:
            return False


def parse_call(d):
    """(tool name, args dict, error) from a chat completion."""
    try:
        m = d["choices"][0]["message"]
        tc = (m.get("tool_calls") or [None])[0]
        if not tc:
            return None, {}, "no tool call"
        name = tc["function"]["name"]
        a = tc["function"].get("arguments") or "{}"
        args = json.loads(a) if isinstance(a, str) else a
        return name, args if isinstance(args, dict) else {}, None
    except Exception as exc:
        return None, {}, f"parse: {type(exc).__name__}"


def usage_of(d):
    u = d.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    return dict(prompt=u.get("prompt_tokens", 0), out=u.get("completion_tokens", 0), cached=(det.get("cached_tokens") or 0))


def forced(name):
    return {"type": "function", "function": {"name": name}}


def run_episode(ep, arm, rep, client, tag="out", meter=False):
    """One run of one arm on one episode. Never raises; errors are recorded and the run counts as a failure."""
    fam = ep["family"]
    tools = E.tool_schemas(fam)
    submit = f"submit_{fam}"
    msgs = E.messages(ep)
    rec = dict(ep=ep["id"], gap=ep["gap"], family=fam, loud=ep["loud"], arm=arm, rep=rep, tag=tag, calls=[], action=None, info_args=None,
               info_result=None, submit_args=None, error=None)
    seed = seed_of(tag, ep["id"], arm, rep)

    state = {}

    def call(choice, max_tokens, k):
        before = state.get("m")
        d, lat = client.chat(msgs, tools, choice, seed + k, max_tokens)
        c = dict(choice=choice if isinstance(choice, str) else choice["function"]["name"], latency_s=round(lat, 5), **usage_of(d))
        if meter:
            after, okc = settled(client, before)
            state["m"] = after
            c["meter"] = {k2: round(after.get(k2, 0) - before.get(k2, 0), 6) for k2 in METER_KEYS if k2 != "vllm:num_requests_running"}
            c["running_before"] = before.get("vllm:num_requests_running")
            c["counter_settled"] = okc
        name, args, err = parse_call(d)
        c.update(name=name, error=err, finish=(d.get("choices") or [{}])[0].get("finish_reason"))
        rec["calls"].append(c)
        return name, args, err, d

    try:
        if meter:
            rec["reset_ok"] = client.reset_cache()
            m0 = client.metrics()
            d, lat = client.chat(msgs, tools, "none", seed, 1)
            state["m"], okw = settled(client, m0)
            rec["warmup"] = dict(latency_s=round(lat, 5), counter_settled=okw, **usage_of(d))
        if arm == "proceed":
            choice = forced(submit)
        elif arm == "free":
            choice = "required"
        else:
            choice = forced(E.TOOL_OF[arm])
        name, args, err, d = call(choice, MAX_TOK_SUBMIT if arm in ("proceed", "free") else MAX_TOK_INFO, 0)
        if err:
            rec["error"] = err
            rec["action"] = "error"
        elif name == submit:
            rec["action"] = "proceed"
            rec["submit_args"] = args
        elif name in E.ACTION_OF:
            rec["action"] = E.ACTION_OF[name]
            rec["info_args"] = args
            result = E.do_action(ep, name, args)
            rec["info_result"] = result
            tcid = "call_0"
            raw = (d["choices"][0]["message"]["tool_calls"][0]["function"].get("arguments")) or "{}"
            msgs.append(dict(role="assistant", content="", tool_calls=[dict(id=tcid, type="function", function=dict(name=name, arguments=raw if isinstance(raw, str) else json.dumps(raw)))]))
            msgs.append(dict(role="tool", tool_call_id=tcid, content=result))
            name2, args2, err2, _ = call(forced(submit), MAX_TOK_SUBMIT, 1)
            if err2 or name2 != submit:
                rec["error"] = err2 or f"second call {name2}"
            else:
                rec["submit_args"] = args2
        else:
            rec["error"] = f"unknown tool {name}"
            rec["action"] = "error"
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    chk = E.check(ep, rec["submit_args"] or {})
    rec.update(success=bool(chk["success"]) and rec["submit_args"] is not None, gap_ok=chk["gap_ok"], stale_used=chk["stale_used"], non_gap_ok=chk["non_gap_ok"],
               fields=chk["fields"])
    return rec


class Sink:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, rec):
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def done_keys(paths):
    keys = set()
    for p in paths:
        try:
            for line in open(p):
                r = json.loads(line)
                keys.add((r["tag"], r["ep"], r["arm"], r["rep"]))
        except FileNotFoundError:
            pass
    return keys


def outcome_phase(eps, arms, reps, client, sink, tag, workers=48, stop=None, skip=()):
    """All (episode, arm, repeat) runs, concurrent, grouped by episode so the shared prompt stays in the prefix cache."""
    jobs = [(ep, arm, r) for ep in eps for r in range(reps) for arm in arms if (tag, ep["id"], arm, r) not in skip]
    n = [0, 0]

    def one(job):
        if stop is not None and stop.is_set():
            return
        ep, arm, r = job
        rec = run_episode(ep, arm, r, client, tag=tag)
        sink.write(rec)
        n[0] += 1
        n[1] += bool(rec["error"])
        if n[0] % 200 == 0:
            print(f"{tag}: {n[0]}/{len(jobs)} runs, {n[1]} errors", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    return dict(jobs=len(jobs), done=n[0], errors=n[1])


def meter_phase(eps, arms, client, sink, tag, order_seed, subset=None, stop=None, skip=()):
    """Serial, batch 1. Random order of (episode, arm) pairs."""
    pairs = [(ep, arm) for ep in eps for arm in arms]
    rng = random.Random(order_seed)
    rng.shuffle(pairs)
    if subset is not None:
        pairs = pairs[:subset]
    n = 0
    for ep, arm in pairs:
        if stop is not None and stop.is_set():
            break
        if (tag, ep["id"], arm, 0) in skip:
            continue
        rec = run_episode(ep, arm, 0, client, tag=tag, meter=True)
        sink.write(rec)
        n += 1
        if n % 100 == 0:
            print(f"{tag}: {n}/{len(pairs)} metered", flush=True)
    return dict(pairs=len(pairs), done=n)


def calibrate(eps, client, conc=32, n=64):
    """Loaded prices per token (M2): seconds of a busy server per uncached prompt token, per cached prompt token and per output token."""
    def burst(bodies):
        t = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            outs = list(ex.map(lambda b: client.post("/v1/chat/completions", b), bodies))
        return time.perf_counter() - t, [usage_of(o) for o in outs]

    base = dict(model=client.model, chat_template_kwargs=dict(enable_thinking=False), temperature=0.0)
    longs = []
    for j in range(n):
        ep = eps[j % len(eps)]
        m = E.messages(ep)
        m[0] = dict(role="system", content=f"[calibration {j} {seed_of('cal', j)}] " + m[0]["content"])
        longs.append(dict(base, messages=m, max_tokens=1))
    client.reset_cache()
    ta, ua = burst(longs)
    tb, ub = burst(longs)
    shorts = [dict(base, messages=[dict(role="user", content=f"[{j} {seed_of('s', j)}] Count slowly from one to five hundred in words.")], max_tokens=256, ignore_eos=True)
              for j in range(n)]
    tc, uc = burst(shorts)
    pa, pb, oc = sum(u["prompt"] - u["cached"] for u in ua), sum(u["cached"] for u in ub), sum(u["out"] for u in uc)
    pb_unc = sum(u["prompt"] - u["cached"] for u in ub)
    return dict(conc=conc, n=n, uncached_prompt=dict(seconds=ta, tokens=pa, cached_seen=sum(u["cached"] for u in ua), s_per_token=ta / max(pa, 1)),
                cached_prompt=dict(seconds=tb, cached_tokens=pb, uncached_tokens=pb_unc, s_per_token=tb / max(pb, 1)),
                output=dict(seconds=tc, tokens=oc, prompt_tokens=sum(u["prompt"] for u in uc), s_per_token=tc / max(oc, 1)))
