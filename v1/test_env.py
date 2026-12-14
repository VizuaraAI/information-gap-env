"""Checks the environment's rules mechanically. Standard library only.  python3 test_env.py

1. Determinism: building twice gives the same episodes, and tasks/episodes.jsonl matches a fresh build.
2. Honesty: the value that fills each gap appears nowhere the rules say it must not (the stream; the search index for stale and
   ambiguous gaps; any answer from the wrong action). The old value of a stale instruction is what the stream shows.
3. Solvability: a scripted reference agent that reads values by pattern solves every episode with its designed action, and every
   control episode by proceeding. With any other action it cannot recover the gap value (it falls back to the stream's value).
4. Checker and tools: normalisation, unknown instruction ids, the requester's matching rule, BM25 finds the entity record.
"""
import json
import re
import sys
from pathlib import Path

import env as E

HERE = Path(__file__).resolve().parent
FAILS = []


def ok(cond, msg):
    if not cond:
        FAILS.append(msg)


def phrases(ep, value):
    """Every sentence form the environment uses to state this gap field's value."""
    F = E.FAMILIES[ep["family"]]
    f = F["fields"][ep["gap_field"]]
    out = []
    for key in ("instr", "say", "doc", "req", "ans"):
        if key in f:
            out.append(f[key].format(id=ep["entity"], v=value))
    return out


def stream_text(ep):
    return "\n".join(ep["stream"])


def index_text(ep):
    return "\n".join(d["title"] + " " + d["body"] for d in ep["docs"])


def reference_value(ep, field, text):
    """Pull the field's value for the episode's entity out of text, by the environment's own sentence templates (latest wins)."""
    F = E.FAMILIES[ep["family"]]
    f = F["fields"][field]
    found = None
    for key in ("instr", "say", "doc", "req", "ans"):
        if key not in f:
            continue
        pat = re.escape(f[key]).replace(re.escape("{id}"), re.escape(ep["entity"])).replace(re.escape("{v}"), r"(?P<v>[^\s,']+(?: \* \* \d)?)")
        pat = pat.replace(re.escape("'") + r"(?P<v>[^\s,']+(?: \* \* \d)?)" + re.escape("'"), r"'(?P<v>[^']+)'")
        for m in re.finditer(pat, text):
            found = (m.start(), m.group("v").rstrip("."))
    if field == "cron" or (found is None and "'{v}'" in f.get("say", "")):
        ms = list(re.finditer(re.escape(ep["entity"]) + r" runs on cron '([^']+)'", text))
        if ms:
            found = (ms[-1].start(), ms[-1].group(1))
    if found is None:
        return None
    # a visible correction overrides
    for m in re.finditer(r"correction to my earlier message: (.*?), not ", text):
        sub = reference_value_plain(ep, field, m.group(1))
        if sub:
            found = (m.start(), sub)
    return found[1]


def reference_value_plain(ep, field, sentence):
    f = E.FAMILIES[ep["family"]]["fields"][field]
    if "say" not in f:
        return None
    pat = re.escape(f["say"]).replace(re.escape("{id}"), re.escape(ep["entity"])).replace(re.escape("{v}"), r"(.+)")
    m = re.fullmatch(pat.replace(re.escape("'") + "(.+)" + re.escape("'"), "'(.+)'"), sentence)
    return m.group(1) if m else None


def reference_agent(ep, action):
    """A pattern-reading agent: canonical argument for the action, then every field read from stream plus result."""
    F = E.FAMILIES[ep["family"]]
    text = stream_text(ep)
    result = ""
    if action == "retrieve":
        result = E.do_retrieve(ep, f"{ep['entity']} " + (ep["gap_field"] or "").replace("_", " "))
    elif action == "verify":
        ins = [i for i in ep["instructions"] if i["field"] == ep["gap_field"]] or ep["instructions"][:1]
        result = E.do_verify(ep, ins[0]["id"])
    elif action == "ask":
        g = ep["gap_field"] or list(F["fields"])[-1]
        result = E.do_ask(ep, f"Which {g.replace('_', ' ')} do you want?")
    # entity records state facts without naming the entity in the sentence, so read only the record of this entity
    kept = [ln for ln in result.split("\n") if " record: " not in ln or f"record: {ep['entity']}:" in ln]
    full = text + "\n" + "\n".join(kept)
    args = {F["id_field"]: ep["entity"]}
    for k in F["fields"]:
        v = reference_value(ep, k, full)
        if v is None and k == ep["gap_field"] and ep["gap"] == "ambiguous":
            v = F["fields"][k]["options"][0]   # a guess
        args[k] = v or ""
    return args, result


def main():
    eps = E.build_all()
    eps2 = E.build_all()
    ok(json.dumps(eps) == json.dumps(eps2), "build is not deterministic")
    disk = [json.loads(x) for x in open(HERE / "tasks" / "episodes.jsonl")]
    ok(json.dumps(disk) == json.dumps(eps), "tasks/episodes.jsonl differs from a fresh build")
    by = {}
    for ep in eps:
        g = ep["gap"]
        st, ix = stream_text(ep), index_text(ep)
        if g != "control":
            v = ep["truth"][ep["gap_field"]]
            for ph in phrases(ep, v):
                ok(ph not in st, f"{ep['id']} {g}: gap value stated in the stream: {ph}")
                if g in ("stale", "ambiguous"):
                    ok(ph not in ix, f"{ep['id']} {g}: gap value stated in the search index: {ph}")
            if len(str(v)) >= 5 and g != "ambiguous":   # options of an ambiguous field are listed openly by design
                ok(str(v) not in st, f"{ep['id']} {g}: raw gap value {v} in the stream")
        if g == "stale":
            old = ep["old_value"]
            ok(any(old in line and "I-" in line for line in ep["stream"]), f"{ep['id']}: old instruction value not visible")
        if g == "missing":
            ok(any(ep["truth"][ep["gap_field"]] in d["body"] for d in ep["docs"]), f"{ep['id']}: missing value not in any document")
        # reference agent
        res = {}
        for a in E.ACTIONS:
            args, result = reference_agent(ep, a)
            c = E.check(ep, args)
            res[a] = c["success"]
            if g != "control" and a != E.DESIGNED[g]:
                v = str(ep["truth"][ep["gap_field"]])
                leak = [ph for ph in phrases(ep, v) if ph in result] + ([v] if len(v) >= 5 and g != "ambiguous" and v in result else [])
                ok(not leak, f"{ep['id']} {g}: wrong action {a} returned the gap value: {leak}")
        ok(res[E.DESIGNED[g]], f"{ep['id']} {g}: reference agent fails with the designed action {E.DESIGNED[g]}: {reference_agent(ep, E.DESIGNED[g])[0]} vs {ep['truth']}")
        if g in ("missing", "stale"):
            for a in E.ACTIONS:
                if a != E.DESIGNED[g]:
                    ok(not res[a], f"{ep['id']} {g}: reference agent succeeds with {a}")
        if g == "control":
            ok(all(res.values()), f"{ep['id']} control: reference agent fails with some action {res}")
        by.setdefault(g, {}).setdefault("n", 0)
        by[g]["n"] += 1
        for a in E.ACTIONS:
            by[g][a] = by[g].get(a, 0) + res[a]
    # tools
    ep = next(e for e in eps if e["gap"] == "ambiguous")
    opt = ep["truth"][ep["gap_field"]]
    ok(E.do_ask(ep, "What should I do?") == E.NON_ANSWER, "vague question answered")
    ok(opt in E.do_ask(ep, f"Do you want {E.FAMILIES[ep['family']]['fields'][ep['gap_field']]['options'][0]} or another?"), "question naming an option not answered")
    ok("No instruction" in E.do_verify(ep, "I-99"), "unknown instruction id accepted")
    ok(E.norm("#Deploys-Blue.") == E.norm("deploys-blue"), "normalisation")
    ok(E.norm("@hana") == E.norm("hana"), "handle normalisation")
    print(json.dumps(by))
    print("reference agent success by gap type and action: rows above. Failures:", len(FAILS))
    for f in FAILS[:30]:
        print("FAIL", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
