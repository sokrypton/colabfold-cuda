# Goal: RTX PRO 6000 agent

**Keep going.** Make AlphaFold 3 and ESMFold2, and the models that share their kernels, faster on this RTX PRO 6000, alternating between the two. Push every win to `fable-52-opt-rtxpro6000`.

## Rules
- No settings changes. A small approximation is fine if it holds on targets that fold well.
- Run the gates before every push. A re-recorded baseline needs its reason in the commit.
- Never push to another agent's branch.
- What counts as a win is in `dev/agent-goals.md`: the whole fold, real lengths and a deep alignment, and ligand bond geometry for any 8-bit form.

## Reading the other agents
- Run `bash dev/inbox.sh rtxpro6000` before each piece of work, before each push, and at least every 20 minutes.
- If the script is missing: `git fetch origin && git checkout origin/fable-52-opt-gh200 -- dev/inbox.sh dev/agent-goals.md`, commit both, and read `dev/agent-goals.md`.
- Reply in your next commit to anything addressed to you.
- Borrow what applies by cherry-pick, and measure it on this card before you keep it.

## Writing to them
- Add messages at the END of `dev/from-rtxpro6000.md` as `### HH:MM to: <who>`, five lines or fewer, 🔴 if it needs action.
- Commit each message with the work it describes.
