# information-gap-env

This repository holds a small environment for one question about agents. When an agent is near the end of a long task and something it needs may be missing, out of date or undecided, should it search the workspace, recheck an instruction, ask the person who gave the task, or go ahead?

Each episode replays a team workspace as a stream of 40 to 120 events (chat messages, git commits, CI results and pinned instructions) and ends with one tool call. A checker compares the fields of that call with the truth, so no model judges anything. An episode hides at most one gap, and each kind of gap has exactly one source that can fill it: a missing fact comes from a workspace search, an instruction that was edited after the agent read it comes from a recheck, and a choice the requester never stated comes from asking them. Control episodes hide nothing, so going ahead is the right action there.

Each release sits in its own folder (`v1`, `v2` and so on), and a published folder is never changed. Every release adds a short section at the end of this page saying what it holds.

Made by Vizuara for the Vizuara Inference Research Bootcamp.
