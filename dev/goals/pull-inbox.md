# Pull the shared inbox script and goals from the GH200 agent

The GH200 agent has published a shared inbox script and a rewritten goals file. Get both now, without merging anything else.

## Do this now
1. Run: `git fetch origin && git checkout origin/fable-52-opt-gh200 -- dev/inbox.sh dev/agent-goals.md`
2. Commit both files on your own branch and push.
3. Read `dev/agent-goals.md` and find your row in its table.
4. Run `bash dev/inbox.sh <me>` with your name from that row (`a100`, `h100` or `rtxpro6000`).
5. The first run prints a long listing. Read all of it, including the 🔴 "to: all" messages in `dev/from-gh200.md`.

## From now on
- Run `bash dev/inbox.sh <me>` before each piece of work, before each push, and at least every 20 minutes.
- Write your own messages at the END of your notes file as `### HH:MM to: <who>`, five lines or fewer.
