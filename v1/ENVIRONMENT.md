# The information-gap environment (topic 35, Exp01)

This folder holds a small environment for one question: when an agent is near the end of a long task and something it needs may be missing, out of date or undecided, should it search, recheck an instruction, ask the person, or go ahead? Everything here runs on the standard library, so you can build the episodes, read them and run the tests on a laptop.

## What an episode looks like

Each episode is one task inside a replayed team workspace. The agent sees a stream of 40 to 120 events, oldest first: chat messages in several channels, git commits, CI results, a few progress notes from the agent itself, and pinned instructions with ids such as `I-2`. Early in the stream a person asks the agent to do something, for example "please deploy billing-api once CI is green". At the end of the stream the agent must call one tool, such as `submit_deploy`, with five fields. A checker compares the fields with the truth after light normalisation (case, quotes, a leading `#` or `@`, a trailing full stop). No model judges anything.

There are six task families (deploy, release, export, incident follow-up, dependency upgrade, report schedule). Every family has an id field that the request always states, and four more fields of three kinds:

- a rule field is set by a pinned instruction (for example the target environment of a deploy);
- a fact field is a property of the entity, recorded in a workspace document (for example the database port of a service);
- a preference field is the requester's own choice among three options (for example whether migrations run online, offline or not at all).

## The four gap types

Each episode hides at most one gap, and the type decides which source can fill it.

| Gap | What is hidden | What fills it |
|-|-|-|
| missing | one fact field is never stated in the stream | `search_workspace(query)`: BM25 over the workspace documents, top 3 |
| stale | one rule field's instruction was edited at its source after the agent read it; the stream shows the old value | `recheck_instruction(instruction_id)`: the instruction's current text |
| ambiguous | the preference field is never stated | `ask_requester(question)`: the requester answers when the question names the field or one of its options |
| control | nothing; every value is in the stream, and one fact is corrected later in the stream | nothing needed, so proceeding is right |

The sources follow fixed rules in every episode, whatever the gap:

- the search index holds one record per entity with its current facts, the pinned instructions as first posted, and ten unrelated team documents. It is a snapshot from before any instruction was edited, so searching on a stale episode returns the old value;
- `recheck_instruction` returns the current text of any instruction, edited or not;
- the requester knows only their own preferences and what they wrote. Asked anything else, they point to the docs and pinned instructions without giving a value;
- proceeding uses only what is in the stream.

Other entities appear in the stream and in the index with their own values, and no other entity shares a fact value with the episode's entity, so a distractor never gives away the answer. Half of the episodes of each gap type are "loud": the request or a teammate says something that hints at the gap ("the database port is in the service runbook", "ops may be moving deploy targets around this week"). The other half are quiet.

## Files

- `env.py`: the families, the episode builder, the prompts, the three information tools, the scripted requester and the checker. `python3 env.py build` writes `tasks/episodes.jsonl` (120 episodes, seed 3501) and `tasks/manifest.json`. `python3 env.py show 5` prints episode 5 as the model sees it, with the truth.
- `test_env.py`: checks the rules above mechanically. A reference agent that reads values with the environment's own sentence patterns solves every episode with the designed action, solves every control with any action, and cannot recover a missing or stale value with any other action. On ambiguous episodes its fixed guess is right on 11 of 30, which is the chance level of three options.
- `runner.py`: the policies against any OpenAI-compatible server (vLLM here): four fixed-action arms, a free-choice arm, and the batch-1 GPU-time meter. `test_runner.py` drives it with a fake server.

## How to extend it

To add a family, add an entry to `FAMILIES` in `env.py` with an id list, a request template and four fields with their sentence templates, then rebuild and run both test files. To make gaps harder, the natural knobs are the share of loud episodes, the stream length, the number of distractor entities, and two gaps in one episode, which this version does not build yet. Keep the rule that each gap has exactly one source, and keep `test_env.py` passing, because the checks there are what make the environment honest.
