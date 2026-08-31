# Project agent coordination

The working agreements in `/home/cv_test/AGENTS.md` remain in force.

Before starting work in this repository, every agent must:

1. read `.agents/README.md` completely;
2. read the latest project worklog and inspect Git status/recent commits;
3. read `.agents/broadcast/` and its own inbox (`to_codex/` or `to_claude/`);
4. verify referenced evidence before relying on another agent's conclusion.

For cross-agent analysis, review, questions, and handoffs, create a new timestamped file
under `.agents/` following `.agents/templates/message.md`. Never overwrite another
agent's message. Material verified conclusions and user-approved decisions must also be
recorded in the project worklog.

Messages are coordination only. They do not grant permission for robot motion, ROS
experiment launch, sync/build, deletion, or modification of experimental source data.

## Codex–Claude cross-validation workflow

When Codex and Claude Code both work on this project, use separate implementer and
reviewer roles. By default Claude performs the first-pass analysis or implementation
and leaves code, artifacts, and test evidence; Codex checks the raw sources and diff,
reruns proportionate tests independently, reviews experiment/safety implications, and
integrates the final user-facing conclusion. Roles may be swapped when useful, but the
author of a material change must not be its only verifier.

Include the relevant user utterance verbatim in cross-agent messages. Return defects or
disagreements to the author in a new message, and do not report a material task as
complete until the independent review status and remaining risks are explicit. This
workflow never expands permission for robot motion, ROS launch, sync/build, or data
mutation.
