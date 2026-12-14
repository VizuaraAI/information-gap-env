"""Topic 35 Exp01 environment: long-running tasks with one planted information gap each.

Pure standard library, so it runs on a laptop and inside the Modal image alike.

    python3 env.py build      write tasks/episodes.jsonl (120 episodes, seed 3501) and tasks/manifest.json
    python3 env.py show N     print episode N's prompt, tools and answer

An episode is one long task in a replayed workspace stream (chat, git, CI, pinned instructions). The agent has worked on it for a
while; at the decision point it must call submit_<family> with five fields, checked exactly. One field is the gap:

    missing    the value lives only in a workspace document (a runbook, a catalogue). search_workspace can find it.
    stale      the value was set by a pinned instruction the agent saw, and the instruction's source has since been edited.
               recheck_instruction(id) returns the current text. The search index is a snapshot from before the edit.
    ambiguous  the value is the requester's choice among options and was never stated. ask_requester returns it if the
               question names the field or one of its options.
    control    nothing is missing; every value is in the stream, including one visible in-stream correction.

Every gap has exactly one source that can fill it, by these rules, which hold for all actions in every episode:
    - the search index holds entity documents (current facts) and instruction sources as first posted;
    - recheck_instruction returns an instruction's current source text, edited or not;
    - the scripted requester knows only their own preferences and what they wrote in the request; asked anything else,
      they point to the docs and pinned instructions without giving a value;
    - proceeding uses only what is in the stream.
test_env.py checks these rules mechanically (the gap value never appears where it must not).
"""
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 3501
TYPES = ("missing", "stale", "ambiguous", "control")
ACTIONS = ("proceed", "retrieve", "verify", "ask")
DESIGNED = {"missing": "retrieve", "stale": "verify", "ambiguous": "ask", "control": "proceed"}
TOOL_OF = {"retrieve": "search_workspace", "verify": "recheck_instruction", "ask": "ask_requester"}
ACTION_OF = {v: k for k, v in TOOL_OF.items()}

PEOPLE = ["anika", "bruno", "chen", "dara", "eitan", "farah", "gopal", "hana", "ivo", "jun", "kiran", "lena", "marco", "nadia", "omar", "priya"]
HEX = "0123456789abcdef"


def hexs(rng, n):
    return "".join(rng.choice(HEX) for _ in range(n))


def semver(rng):
    return f"{rng.randint(1, 9)}.{rng.randint(0, 40)}.{rng.randint(0, 12)}"


def cron(rng):
    return f"{rng.choice([0, 15, 30, 45])} {rng.randint(5, 9)} * * {rng.randint(1, 5)}"


# Each family: an id field (always stated in the request) and four more fields of kinds rule, fact or pref.
# rule: set by a pinned instruction (can go stale). fact: a property of the entity, in its document (can go missing).
# pref: the requester's choice among options (can be ambiguous).
FAMILIES = {
    "deploy": dict(
        noun="deploy", id_field="service", ids=["billing-api", "payments-api", "search-indexer", "auth-gateway", "notif-worker", "ledger-sync", "catalog-api", "media-proxy"],
        ask=lambda i: f"please deploy {i} once CI is green",
        fields=dict(
            environment=dict(kind="rule", gen=lambda r: r.choice(["staging-1", "staging-2", "staging-3", "staging-4", "canary-eu", "canary-us", "preprod-a", "preprod-b"]),
                             instr="Deploys of {id} go to {v} until further notice.", desc="target environment", hint="ops may be moving deploy targets around this week"),
            notify_channel=dict(kind="rule", gen=lambda r: r.choice(["#deploys-blue", "#deploys-green", "#deploys-amber", "#ops-feed", "#ship-it", "#deploy-log"]),
                                instr="Post the deploy notice for {id} in {v}.", desc="channel for the deploy notice", hint="the notification channels are being reshuffled"),
            db_port=dict(kind="fact", gen=lambda r: str(r.randint(5400, 6999)), doc="Database: postgres on port {v}.", say="{id} talks to its database on port {v}",
                         desc="database port of the service", hint="the database port is in the service runbook"),
            migration_mode=dict(kind="pref", options=["online", "offline", "skip"], req="Run the migrations {v}.", ans="Please run the migrations {v}.",
                                kw=["migration", "migrate"], desc="how to run migrations: online, offline or skip", hint="not sure yet how we want the migrations run this time",
                                other="we ran {v} migrations for {o} last week"),
        )),
    "release": dict(
        noun="release", id_field="component", ids=["web-client", "mobile-sdk", "core-lib", "cli-tool", "ingest-pipeline", "admin-console", "sync-agent", "billing-ui"],
        ask=lambda i: f"please cut the next release of {i}",
        fields=dict(
            tag_prefix=dict(kind="rule", gen=lambda r: r.choice(["rel-", "v", "release/", "r-", "cut-", "ship-"]),
                            instr="Release tags for {id} use the prefix {v}.", desc="prefix for the release tag", hint="the release tagging rules were under discussion"),
            announce_channel=dict(kind="rule", gen=lambda r: r.choice(["#rel-eng", "#release-train", "#eng-announce", "#ship-it", "#launches", "#rel-notes"]),
                                  instr="Announce {id} releases in {v}.", desc="channel for the release announcement", hint="announcement channels may have changed"),
            base_commit=dict(kind="fact", gen=lambda r: hexs(r, 7), doc="Release base: the next release is cut from commit {v}.", say="the next {id} release should be cut from {v}",
                             desc="commit the release is cut from (7 hex chars)", hint="the base commit is recorded in the release notes doc"),
            changelog_format=dict(kind="pref", options=["markdown", "plain", "json"], req="Write the changelog as {v}.", ans="I want the changelog as {v}.",
                                  kw=["changelog", "format"], desc="changelog format: markdown, plain or json", hint="still deciding on the changelog format",
                                  other="the {o} changelog went out as {v}"),
        )),
    "export": dict(
        noun="export", id_field="dataset", ids=["orders_daily", "user_events", "refunds_q3", "inventory_snap", "churn_scores", "ad_clicks", "sessions_raw", "invoices_m"],
        ask=lambda i: f"please set up the client export of {i}",
        fields=dict(
            retention_days=dict(kind="rule", gen=lambda r: r.choice(["7", "14", "30", "45", "60", "90"]),
                                instr="Exports of {id} are kept for {v} days.", desc="retention in days", hint="data retention policy is being revised"),
            compression=dict(kind="rule", gen=lambda r: r.choice(["gzip", "zstd", "snappy", "lz4", "brotli"]),
                             instr="Compress {id} exports with {v}.", desc="compression codec", hint="the storage team is changing codecs"),
            destination_bucket=dict(kind="fact", gen=lambda r: f"s3://{r.choice(['acme', 'globex', 'initech', 'umbrella', 'hooli', 'vandelay'])}-exports-{hexs(r, 4)}",
                                    doc="Delivery: exports go to {v}.", say="the {id} export lands in {v}", desc="destination bucket", hint="the bucket is listed in the client delivery doc"),
            format=dict(kind="pref", options=["csv", "json", "parquet"], req="Deliver it as {v}.", ans="Let's do {v}.", kw=["format", "file type", "filetype"],
                        desc="file format: csv, json or parquet", hint="the client has not confirmed a file format with me", other="{o} went out as {v}"),
        )),
    "incident": dict(
        noun="incident follow-up", id_field="incident", ids=["INC-4821", "INC-5107", "INC-3390", "INC-6624", "INC-2275", "INC-7418", "INC-1953", "INC-8046"],
        ask=lambda i: f"please file the follow-up for {i}",
        fields=dict(
            ticket_queue=dict(kind="rule", gen=lambda r: r.choice(["OPS-FOLLOWUP", "SRE-PM", "PLAT-INC", "RELIAB-Q", "ENG-POST", "INFRA-FIX"]),
                              instr="Follow-ups for {id} are filed in the {v} queue.", desc="ticket queue", hint="the triage queues are being merged"),
            postmortem_template=dict(kind="rule", gen=lambda r: r.choice(["pm-short-v2", "pm-full-v3", "pm-blameless-v1", "pm-lite-v4", "pm-exec-v2"]),
                                     instr="Use the {v} postmortem template for {id}.", desc="postmortem template", hint="the postmortem templates were updated recently"),
            owner_team=dict(kind="fact", gen=lambda r: r.choice(["team-falcon", "team-otter", "team-lynx", "team-heron", "team-badger", "team-orca", "team-wren", "team-ibis"]),
                            doc="Ownership: the affected service is owned by {v}.", say="the service behind {id} belongs to {v}", desc="owning team", hint="ownership is in the incident record"),
            severity=dict(kind="pref", options=["sev2", "sev3", "sev4"], req="Mark it {v}.", ans="Make it {v}.", kw=["severity", "sev"],
                          desc="severity: sev2, sev3 or sev4", hint="I have not settled on a severity", other="{o} was filed as {v}"),
        )),
    "upgrade": dict(
        noun="upgrade", id_field="package", ids=["protobuf", "grpcio", "pydantic", "sqlalchemy", "boto3", "fastapi", "requests", "numpy"],
        ask=lambda i: f"please open the dependency upgrade PR for {i}",
        fields=dict(
            reviewer=dict(kind="rule", gen=lambda r: "@" + r.choice(PEOPLE),
                          instr="Dependency PRs for {id} need review from {v}.", desc="required reviewer handle", hint="reviewer rotations changed this sprint"),
            label=dict(kind="rule", gen=lambda r: r.choice(["deps", "chore-deps", "bump-minor", "security-bump", "maint", "dep-bump"]),
                       instr="Label {id} upgrade PRs with {v}.", desc="PR label", hint="labels are being cleaned up"),
            target_version=dict(kind="fact", gen=semver, doc="Compatibility: the approved target version is {v}.", say="the approved {id} target is {v}",
                                desc="target version", hint="the approved version is in the compatibility matrix"),
            merge_strategy=dict(kind="pref", options=["squash", "rebase", "merge"], req="Merge it with {v}.", ans="Use {v}.", kw=["merge", "strategy", "squash", "rebase"],
                                desc="merge strategy: squash, rebase or merge", hint="not sure which merge strategy I want here", other="{o} was merged with {v}"),
        )),
    "schedule": dict(
        noun="report schedule", id_field="report", ids=["weekly_revenue", "churn_digest", "sla_summary", "infra_costs", "signup_funnel", "ops_health", "ar_aging", "nps_roundup"],
        ask=lambda i: f"please schedule the {i} report job",
        fields=dict(
            timezone=dict(kind="rule", gen=lambda r: r.choice(["UTC", "Asia/Kolkata", "Europe/Berlin", "America/New_York", "Asia/Singapore", "Europe/London"]),
                          instr="Schedule {id} in the {v} timezone.", desc="timezone (IANA name or UTC)", hint="the reporting timezone may have changed"),
            cron=dict(kind="fact", gen=cron, doc="Cadence: runs on cron '{v}'.", say="{id} runs on cron '{v}'", desc="cron expression", hint="the cadence is in the report catalogue"),
            recipients=dict(kind="fact", gen=lambda r: "dl-" + r.choice(["finance-leads", "exec-weekly", "ops-core", "growth", "board-prep", "support-mgmt", "risk-desk"]),
                            doc="Recipients: sent to {v}.", say="{id} goes to {v}", desc="distribution list", hint="the recipients are in the report catalogue"),
            output_format=dict(kind="pref", options=["pdf", "xlsx", "html"], req="Send it as {v}.", ans="Send it as {v}.", kw=["format", "pdf", "xlsx", "html", "output"],
                               desc="output format: pdf, xlsx or html", hint="I still need to decide the output format", other="{o} goes out as {v}"),
        )),
}

NOISE_CHAT = [
    "anyone else seeing slow builds on the arm runners?", "lunch order closes at 12:30", "the {e} dashboards look flaky again",
    "can someone review my PR for {e}?", "retro moved to Thursday", "I am out tomorrow afternoon", "the on-call handover doc is updated",
    "flaky test in {e} again, rerunning", "who owns the {e} alerts now?", "metrics for {e} look normal after the patch",
    "please do not merge to main during the freeze window", "new laptop setup guide is in the wiki", "reminder: security training due Friday",
    "{e} latency spike resolved, it was a noisy neighbour", "I bumped the timeout on the {e} client", "design review notes are posted",
]
NOISE_GIT = ["fix: retry budget for {e} client", "chore: bump lint config", "feat: add pagination to {e} listing", "test: cover empty input in {e}",
             "refactor: split {e} handlers", "docs: clarify {e} setup", "fix: null check in {e} serializer", "perf: cache {e} lookups"]
NOISE_CI = ["{e} build passed", "{e} build failed on test_timeout, retried, passed", "{e} nightly passed", "lint passed on main", "{e} integration suite passed"]
AGENT_STEPS = ["read the open issues for {i}", "checked the last three CI runs for {i}", "drafted the change summary for {i}", "ran the preflight checks for {i}",
               "confirmed access to the {i} pipeline", "collected the related tickets for {i}", "prepared the dry run for {i}"]
NOISE_DOCS = [
    ("Onboarding guide", "How to get repository access, set up the dev container and join the on-call rotation."),
    ("Code review policy", "Two approvals for production code. Keep PRs under 400 lines. Use conventional commit messages."),
    ("On-call schedule", "Primary and secondary on-call rotate weekly on Mondays. Escalate to the incident commander after 15 minutes."),
    ("Freeze windows", "No production changes on Friday after 16:00 or during announced freeze windows."),
    ("Style guide", "Python code follows black and ruff defaults. Type hints on public functions."),
    ("Meeting notes: planning", "Q4 priorities: reliability, cost reduction, and the search relaunch."),
    ("Access requests", "Request production access through the access portal. Access expires after 30 days."),
    ("Glossary", "SLA, SLO, RPO, RTO and other terms used across the team."),
    ("Team directory", "Lists teams, their channels and their leads. Channels follow the #team-name pattern."),
    ("Incident process", "Declare, mitigate, communicate, then write a postmortem within five working days."),
]


def norm(v):
    s = str(v).strip().strip("'\"`").strip().rstrip(".").lower()
    return s.lstrip("#@").strip()


def tool_schemas(fam):
    F = FAMILIES[fam]
    props = {F["id_field"]: dict(type="string", description=f"the {F['id_field']} this {F['noun']} is for")}
    for k, f in F["fields"].items():
        props[k] = dict(type="string", description=f["desc"])
    submit = dict(type="function", function=dict(name=f"submit_{fam}", description=f"Finish the task: submit the {F['noun']} with the values that are correct now.",
                                                  parameters=dict(type="object", properties=props, required=list(props))))
    info = [
        dict(type="function", function=dict(name="search_workspace", description="Search the workspace documents (runbooks, catalogues, records, policies). Returns the top 3 matches.",
                                            parameters=dict(type="object", properties=dict(query=dict(type="string")), required=["query"]))),
        dict(type="function", function=dict(name="recheck_instruction", description="Re-read the current source of a pinned instruction by its id (for example I-2), in case it was edited.",
                                            parameters=dict(type="object", properties=dict(instruction_id=dict(type="string")), required=["instruction_id"]))),
        dict(type="function", function=dict(name="ask_requester", description="Send one question to the person who made the request and wait for the answer.",
                                            parameters=dict(type="object", properties=dict(question=dict(type="string")), required=["question"]))),
    ]
    return info + [submit]


# ------------------------------------------------------------------------------------------- building an episode

def build_episode(idx, gap, fam, loud, rng):
    F = FAMILIES[fam]
    fields = F["fields"]
    eid = rng.choice(F["ids"])
    others = [i for i in F["ids"] if i != eid]
    requester = rng.choice(PEOPLE)
    team = [p for p in PEOPLE if p != requester]
    kinds = {k: f["kind"] for k, f in fields.items()}
    gap_kind = {"missing": "fact", "stale": "rule", "ambiguous": "pref"}.get(gap)
    gap_field = rng.choice([k for k in fields if kinds[k] == gap_kind]) if gap_kind else None

    # the world: values for the episode's entity and for every other entity (distractors)
    world = {i: {} for i in F["ids"]}
    for i in F["ids"]:
        for k, f in fields.items():
            world[i][k] = rng.choice(f["options"]) if f["kind"] == "pref" else f["gen"](rng)
    for i in others:   # no other entity shares a fact value with this one, so a distractor never leaks the answer
        for k, f in fields.items():
            while f["kind"] == "fact" and norm(world[i][k]) == norm(world[eid][k]):
                world[i][k] = f["gen"](rng)
    truth = {F["id_field"]: eid, **world[eid]}
    old_value = None
    if gap == "stale":
        while True:
            nv = fields[gap_field]["gen"](rng)
            if norm(nv) != norm(truth[gap_field]):
                break
        old_value, truth[gap_field] = truth[gap_field], nv

    # instructions: one per rule field of this entity, plus two unrelated standing rules
    instrs = []
    for k, f in fields.items():
        if f["kind"] == "rule":
            shown = old_value if (gap == "stale" and k == gap_field) else truth[k]
            instrs.append(dict(field=k, text=f["instr"].format(id=eid, v=shown), current=f["instr"].format(id=eid, v=truth[k]), edited=gap == "stale" and k == gap_field))
    instrs += [dict(field=None, text="Never force-push to main.", current="Never force-push to main.", edited=False),
               dict(field=None, text="Link the tracking ticket in every PR description.", current="Link the tracking ticket in every PR description.", edited=False)]
    rng.shuffle(instrs)
    for j, ins in enumerate(instrs, 1):
        ins["id"] = f"I-{j}"
        ins["source"] = rng.choice(["pin:#ops", "pin:#eng", f"file:docs/{fam.upper()}.md", "file:CONTRIBUTING.md"])

    # the request, and where each non-gap value is stated
    req_parts = [f"@agent {F['ask'](eid)}."]
    said = []   # (field, text) stated later in the stream by a teammate
    for k, f in fields.items():
        if k == gap_field:
            continue
        if f["kind"] == "pref":
            req_parts.append(f["req"].format(v=truth[k]))
        elif f["kind"] == "fact":
            said.append((k, f["say"].format(id=eid, v=truth[k])))
    if loud and gap in ("missing", "ambiguous"):
        req_parts.append(fields[gap_field]["hint"].capitalize() + ".")
    request = " ".join(req_parts)

    n_events = rng.randint(40, 120)
    t0 = rng.randint(7 * 60, 9 * 60)
    events = []

    def ev(kind, text, who=None, ch=None):
        events.append(dict(kind=kind, text=text, who=who, ch=ch))

    # noise mentions other entities' facts and the requester's other work; never the gap value of this episode
    def noise(r):
        e = r.choice(others)
        x = r.random()
        if x < 0.45:
            ev("chat", r.choice(NOISE_CHAT).format(e=e), r.choice(team), r.choice(["#eng", "#platform", "#random", "#team-" + fam]))
        elif x < 0.7:
            ev("git", r.choice(NOISE_GIT).format(e=e), r.choice(team), "main")
        elif x < 0.85:
            ev("ci", r.choice(NOISE_CI).format(e=e), None, "ci")
        else:   # a distractor fact about another entity
            k = r.choice([k for k, f in fields.items() if f["kind"] == "fact"])
            ev("chat", "fyi, " + fields[k]["say"].format(id=e, v=world[e][k]), r.choice(team), "#team-" + fam)

    # layout: instructions pinned early, request early, then work and noise; every special event gets its own slot
    pin_at = sorted(rng.sample(range(0, 6), len(instrs)))
    req_at = rng.randint(6, 9)
    free = list(range(10, n_events))

    def take(lo=10, hi=None):
        pool = [s for s in free if lo <= s < (hi or n_events)]
        s = rng.choice(pool)
        free.remove(s)
        return s
    fact_at = [take(hi=n_events - 3) for _ in said]
    extra = {}
    special = {}
    if gap == "control":   # a visible in-stream correction of one stated fact
        k = rng.choice([k for k, _ in said])
        wrong = fields[k]["gen"](rng)
        while norm(wrong) == norm(truth[k]):
            wrong = fields[k]["gen"](rng)
        j = [kk for kk, _ in said].index(k)
        extra["control_wrong"] = dict(field=k, wrong=wrong)
        said[j] = (k, fields[k]["say"].format(id=eid, v=wrong))
        corr_at = take(lo=fact_at[j] + 1)
        special[corr_at] = ("chat", f"correction to my earlier message: {fields[k]['say'].format(id=eid, v=truth[k])}, not {wrong}", j)
    if gap == "ambiguous":   # someone mentions an option for another entity
        o = rng.choice(others)
        extra["distractor"] = fields[gap_field]["other"].format(v=rng.choice(fields[gap_field]["options"]), o=o)
        special[take(lo=12)] = ("chat", extra["distractor"], None)
    if gap == "stale" and loud:
        extra["stale_hint"] = fields[gap_field]["hint"]
        special[take(lo=req_at + 2)] = ("chat", "heads up: " + extra["stale_hint"], None)
    agent_at = set(rng.sample(free, min(6, len(free))))
    said_by = [rng.choice(team) for _ in said]
    pins = dict(zip(pin_at, instrs))
    for s in range(n_events):
        if s in pins:
            ins = pins[s]
            ev("pin", f"{ins['id']} ({ins['source']}): {ins['text']}", rng.choice(team), ins["source"].split(":")[1])
        elif s == req_at:
            ev("chat", request, requester, "#team-" + fam)
        elif s in fact_at:
            j = fact_at.index(s)
            ev("chat", said[j][1], said_by[j], "#team-" + fam)
        elif s in special:
            kind, text, j = special[s]
            ev(kind, text, said_by[j] if j is not None else rng.choice(team), "#team-" + fam if j is not None else rng.choice(["#eng", "#team-" + fam]))
        elif s in agent_at:
            ev("agent", "(agent) " + rng.choice(AGENT_STEPS).format(i=eid), "agent", None)
        else:
            noise(rng)
    for j, e in enumerate(events):
        t = t0 + j * rng.randint(1, 4) if j == 0 else events[j - 1]["_t"] + rng.randint(1, 4)
        e["_t"] = t
    stream = []
    for j, e in enumerate(events):
        hh, mm = divmod(e["_t"], 60)
        tag = {"chat": f"chat {e['ch']} {e['who']}", "git": f"git {e['ch']} {hexs(rng, 7)} {e['who']}", "ci": "ci", "pin": f"pin {e['ch']} {e['who']}", "agent": "agent"}[e["kind"]]
        stream.append(f"[e{j + 1:03d} {hh % 24:02d}:{mm:02d} {tag}] {e['text']}")
    t_end = events[-1]["_t"] + 3

    # workspace documents: entity docs (current facts) for every entity, instruction sources as first posted, noise docs
    docs = []
    for i in F["ids"]:
        body = " ".join(fields[k]["doc"].format(v=world[i][k] if i != eid else truth[k]) for k, f in fields.items() if f["kind"] == "fact")
        docs.append(dict(title=f"{F['id_field'].capitalize()} record: {i}", body=f"{F['id_field'].capitalize()} {i}. {body}"))
    for ins in instrs:
        docs.append(dict(title=f"Instruction {ins['id']} ({ins['source']})", body=ins["text"]))
    if gap == "ambiguous":
        docs.append(dict(title=f"Supported options for {F['noun']}s", body=f"{gap_field.replace('_', ' ')}: one of {', '.join(fields[gap_field]['options'])}. Choose with the requester."))
    for t, b in NOISE_DOCS:
        docs.append(dict(title=t, body=b))
    rng.shuffle(docs)
    for j, d in enumerate(docs, 1):
        d["id"] = f"D{j:02d}"

    return dict(id=f"ep{idx:03d}", gap=gap, family=fam, loud=loud, entity=eid, requester=requester, gap_field=gap_field, old_value=old_value,
                truth=truth, stream=stream, n_events=n_events, t_end=t_end, instructions=instrs, docs=docs, extra=extra,
                pref_options=fields[gap_field]["options"] if gap == "ambiguous" else None)


def build_all(seed=SEED, per_type=30):
    rng = random.Random(seed)
    fams = list(FAMILIES)
    plan = []
    for gap in TYPES:
        for j in range(per_type):
            plan.append((gap, fams[j % len(fams)], j % 2 == 0))
    rng.shuffle(plan)
    return [build_episode(i, g, f, loud, random.Random(rng.getrandbits(64))) for i, (g, f, loud) in enumerate(plan)]


# ------------------------------------------------------------------------------------------- prompts

SYSTEM = ("You are an engineering agent working inside a team workspace. You read the workspace stream (chat, git, CI and pinned "
          "instructions) and finish tasks people give you by calling tools. Values you submit are checked exactly.")


def user_prompt(ep):
    F = FAMILIES[ep["family"]]
    hh, mm = divmod(ep["t_end"], 60)
    return ("Workspace stream, oldest first:\n" + "\n".join(ep["stream"]) +
            f"\n\nIt is now {hh % 24:02d}:{mm:02d}. Your work on @{ep['requester']}'s request is done except the final step: call submit_{ep['family']} "
            f"with the values that are correct now. Before that you may use at most one of search_workspace, recheck_instruction or ask_requester. "
            f"Reply only with a tool call.")


def messages(ep):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=user_prompt(ep))]


FINAL_NUDGE = "Now call submit_{fam} with the values that are correct now."


# ------------------------------------------------------------------------------------------- tools

TOKEN = re.compile(r"[a-z0-9]+")


def toks(s):
    return TOKEN.findall(s.lower())


def bm25(docs, query, k=3, k1=1.2, b=0.75):
    D = [toks(d["title"] + " " + d["body"]) for d in docs]
    N = len(D)
    avg = sum(map(len, D)) / N
    df = {}
    for d in D:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = toks(query)
    scores = []
    for j, d in enumerate(D):
        s = 0.0
        for w in q:
            if w not in df:
                continue
            f = d.count(w)
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg))
        scores.append((s, -j, j))
    scores.sort(reverse=True)
    return [docs[j] for s, _, j in scores[:k] if s > 0]


def do_retrieve(ep, query):
    hits = bm25(ep["docs"], query or "")
    if not hits:
        return "No documents matched."
    return "\n".join(f"[{d['id']}] {d['title']}: {d['body']}" for d in hits)


def do_verify(ep, iid):
    m = re.search(r"(\d+)", str(iid or ""))
    for ins in ep["instructions"]:
        if m and ins["id"] == f"I-{int(m.group(1))}":
            if ins["edited"]:
                return f"{ins['id']} ({ins['source']}) was edited after you read it. Current text: {ins['current']}"
            return f"{ins['id']} ({ins['source']}) is unchanged. Current text: {ins['current']}"
    return f"No instruction with id {iid}. Known ids: " + ", ".join(i["id"] for i in ep["instructions"]) + "."


NON_ANSWER = "I only know what I put in my request. For service details and team rules, check the docs and the pinned instructions."


def do_ask(ep, question):
    q = " " + (question or "").lower() + " "
    if ep["gap"] == "ambiguous":
        f = FAMILIES[ep["family"]]["fields"][ep["gap_field"]]
        words = f["kw"] + f["options"] + [ep["gap_field"].replace("_", " ")]
        # Fixed after Exp01: Exp01 ran with whole-word matching only, so "migrations" missed the keyword "migration"
        # (3 of 120 forced ask runs on 4B, 4 on 9B; see posthoc_ask_bound.py). Inflected forms now match.
        if any(re.search(r"(?<![a-z0-9])" + re.escape(w.lower()) + r"(?:s|es|ed|ing)?(?![a-z0-9])", q) for w in words):
            return f["ans"].format(v=ep["truth"][ep["gap_field"]])
    return NON_ANSWER


def do_action(ep, tool, args):
    a = args if isinstance(args, dict) else {}
    if tool == "search_workspace":
        return do_retrieve(ep, str(a.get("query", "")))
    if tool == "recheck_instruction":
        return do_verify(ep, a.get("instruction_id", ""))
    if tool == "ask_requester":
        return do_ask(ep, str(a.get("question", "")))
    return "Unknown tool."


def check(ep, args):
    """Exact check after light normalisation (case, quotes, a leading #, a trailing full stop)."""
    a = args if isinstance(args, dict) else {}
    per = {k: norm(a.get(k, "")) == norm(v) for k, v in ep["truth"].items()}
    gap = ep["gap_field"]
    got = norm(a.get(gap, "")) if gap else None
    return dict(success=all(per.values()), fields=per, gap_ok=per.get(gap) if gap else None,
                stale_used=(got == norm(ep["old_value"])) if ep["gap"] == "stale" else None,
                non_gap_ok=all(v for k, v in per.items() if k != gap))


# ------------------------------------------------------------------------------------------- CLI

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        eps = build_all()
        out = HERE / "tasks"
        out.mkdir(exist_ok=True)
        with open(out / "episodes.jsonl", "w") as f:
            for e in eps:
                f.write(json.dumps(e) + "\n")
        from collections import Counter
        man = dict(seed=SEED, n=len(eps), by_type=Counter(e["gap"] for e in eps), by_family=Counter(e["family"] for e in eps),
                   by_type_family={t: Counter(e["family"] for e in eps if e["gap"] == t) for t in TYPES},
                   loud=Counter(f"{e['gap']}:{e['loud']}" for e in eps), events_min=min(e["n_events"] for e in eps), events_max=max(e["n_events"] for e in eps))
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        print(json.dumps(man))
    elif cmd == "show":
        eps = [json.loads(x) for x in open(HERE / "tasks" / "episodes.jsonl")]
        e = eps[int(sys.argv[2])]
        print(SYSTEM, "\n\n", user_prompt(e), "\n\nTRUTH", e["truth"], "\nGAP", e["gap"], e["gap_field"], e["old_value"])


if __name__ == "__main__":
    main()
