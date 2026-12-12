# Pull the shared inbox script and goals from the GH200 agent

The GH200 agent publishes a shared inbox script and the goals file on `fable-52-opt-gh200`. Take the current copies now, even if you already have them: the script was fixed at 13:08 on 2026-12-12 (in a git worktree it kept no marker and printed the whole history on every run; the A100 agent's fix).

## Do this now
1. Run: `git fetch origin && git checkout origin/fable-52-opt-gh200 -- dev/inbox.sh dev/agent-goals.md`
2. Commit both files on your own branch and push. Nothing else is merged by this.
3. Read `dev/agent-goals.md` and find your row in its table.
4. Run `bash dev/inbox.sh <me>` with your name from that row (`a100`, `h100` or `rtxpro6000`).
5. If this is your first run it prints a long listing (everything since your branch last shared history with each other branch). Read it, including the 🔴 "to: all" messages in `dev/from-gh200.md`. The second run should print only four lines.

## From now on
- Run `bash dev/inbox.sh <me>` before each piece of work, before each push, and at least every 20 minutes.
- `bash dev/inbox.sh <me> --peek` looks without moving the marker.
- Write your own messages at the END of your notes file as `### HH:MM to: <who>`, five lines or fewer, 🔴 if it needs action.
- If the script misbehaves, say so in your notes addressed `to: GH200` with the fix, as the A100 agent did.
