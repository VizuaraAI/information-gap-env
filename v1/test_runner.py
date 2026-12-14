"""Drives runner.py with a fake server that reads values by pattern (test_env.reference_value). python3 test_runner.py

Checks: every arm's message flow (forced tool, tool result appended, forced submit), the record fields, free choice, meter
bookkeeping, and that the fake agent's success table equals test_env's reference table (designed action always succeeds).
"""
import json
import sys
from collections import defaultdict

import env as E
import runner as R
import test_env as T


class FakeClient:
    def __init__(self, eps):
        self.by_prompt = {E.user_prompt(e): e for e in eps}
        self.model = "fake"
        self.n = 0
        self.resets = 0

    def chat(self, messages, tools, tool_choice, seed, max_tokens, extra=None):
        self.n += 1
        ep = self.by_prompt[messages[1]["content"]]
        names = [t["function"]["name"] for t in tools]
        assert names[:3] == ["search_workspace", "recheck_instruction", "ask_requester"] and names[3] == f"submit_{ep['family']}"
        if tool_choice == "none":
            return dict(choices=[dict(message=dict(content="x"), finish_reason="length")], usage=dict(prompt_tokens=100, completion_tokens=1)), 0.01
        if tool_choice == "required":
            want = E.DESIGNED[ep["gap"]]
            name = names[3] if want == "proceed" else E.TOOL_OF[want]
        else:
            name = tool_choice["function"]["name"]
        if name == "search_workspace":
            args = dict(query=f"{ep['entity']} {(ep['gap_field'] or '').replace('_', ' ')}")
        elif name == "recheck_instruction":
            ins = [i for i in ep["instructions"] if i["field"] == ep["gap_field"]] or ep["instructions"][:1]
            args = dict(instruction_id=ins[0]["id"])
        elif name == "ask_requester":
            args = dict(question=f"Which {(ep['gap_field'] or 'format').replace('_', ' ')} do you want?")
        else:
            result = messages[-1]["content"] if messages[-1]["role"] == "tool" else ""
            kept = [ln for ln in result.split("\n") if " record: " not in ln or f"record: {ep['entity']}:" in ln]
            text = "\n".join(ep["stream"]) + "\n" + "\n".join(kept)
            F = E.FAMILIES[ep["family"]]
            args = {F["id_field"]: ep["entity"]}
            for k in F["fields"]:
                args[k] = T.reference_value(ep, k, text) or F["fields"][k].get("options", [""])[0]
        msg = dict(content=None, tool_calls=[dict(id="c1", type="function", function=dict(name=name, arguments=json.dumps(args)))])
        return dict(choices=[dict(message=msg, finish_reason="tool_calls")], usage=dict(prompt_tokens=1000 + 10 * len(messages), completion_tokens=40,
                                                                                         prompt_tokens_details=dict(cached_tokens=512))), 0.05

    def metrics(self):
        return {"vllm:request_inference_time_seconds_sum": 0.1 * self.n, "vllm:request_inference_time_seconds_count": float(self.n), "vllm:num_requests_running": 0.0}

    def reset_cache(self):
        self.resets += 1
        return True


def main():
    eps = E.build_all()
    c = FakeClient(eps)
    fails = []
    table = defaultdict(lambda: defaultdict(int))
    for ep in eps:
        for arm in E.ACTIONS + ("free",):
            r = R.run_episode(ep, arm, 0, c)
            if r["error"]:
                fails.append(f"{ep['id']} {arm} error {r['error']}")
            want_calls = 1 if (arm == "proceed" or (arm == "free" and E.DESIGNED[ep["gap"]] == "proceed")) else 2
            if len(r["calls"]) != want_calls:
                fails.append(f"{ep['id']} {arm}: {len(r['calls'])} calls")
            table[ep["gap"]][arm] += r["success"]
            if arm == "free" and r["action"] != E.DESIGNED[ep["gap"]]:
                fails.append(f"{ep['id']} free took {r['action']}")
    for g in E.TYPES:
        if table[g][E.DESIGNED[g]] != 30 or table[g]["free"] != 30:
            fails.append(f"{g}: designed {table[g][E.DESIGNED[g]]}/30 free {table[g]['free']}/30")
    r = R.run_episode(eps[0], "retrieve", 0, c, tag="meter1", meter=True)
    if not (r["reset_ok"] and "warmup" in r and all("meter" in x for x in r["calls"])):
        fails.append("meter bookkeeping")
    if any(abs(x["meter"]["vllm:request_inference_time_seconds_sum"] - 0.1) > 1e-9 for x in r["calls"]):
        fails.append("meter delta")
    print(json.dumps({g: dict(v) for g, v in table.items()}))
    print("failures:", len(fails))
    for f in fails[:20]:
        print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
