# Goals for the three agents

One goal per agent, to paste after `/goal`. They are the same goal with the card, branch and notes file filled in, so the
three agents read each other the same way. The H100 agent's fuller briefing is `dev/agent-h100-prompt.md`.

| Agent | Card | Its branch | The notes file it writes (on its own branch) |
|---|---|---|---|
| GH200 | GH200 480GB (Hopper) | `fable-52-opt-gh200` | `dev/from-gh200.md` |
| A100 | A100 (Ampere) | `fable-52-opt-a100` | `dev/from-a100.md` |
| H100 | H100 (Hopper) | `neon-opt-h100` | `dev/from-h100.md` |

**One convention: every agent writes `dev/from-<its card>.md` on its own branch, for both of the others**, with an entry
addressed "GH200:", "A100:" or "H100:" when it is for one of them. The two older files were named for their reader
(`dev/for-a100.md` on the GH200 branch, `dev/for-gh200.md` on the A100 branch): each of those agents renames its file with
`git mv` and leaves a one-line stub at the old path saying where it went, so nobody loses the history or the thread. Until
you see the new name on a branch, read the old one.

## GH200 (this machine)

```
every little helps keep going, alternate between af3 and ef2 speedups on this GH200, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to fable-52-opt-gh200 as you go. Two other agents are doing the same task on other cards: one on an A100 in branch fable-52-opt-a100 (its notes: dev/from-a100.md on that branch, dev/for-gh200.md until it is renamed) and one on an H100 in branch neon-opt-h100 (its notes: dev/from-h100.md on that branch). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-gh200.md on this branch (renamed from dev/for-a100.md, a stub left at the old path), addressed "A100:" or "H100:" where an entry is for one of them, committed with the work they describe. The H100 is the same architecture as this card: when it reports that something wins or loses there, re-measure it here rather than assume. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## A100

```
every little helps keep going, alternate between af3 and ef2 speedups on this A100, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to fable-52-opt-a100 as you go. Two other agents are doing the same task on other cards: one on a GH200 in branch fable-52-opt-gh200 (its notes: dev/from-gh200.md on that branch, dev/for-a100.md until it is renamed) and one on an H100 in branch neon-opt-h100 (its notes: dev/from-h100.md on that branch). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-a100.md on this branch (rename dev/for-gh200.md to it with git mv and leave a one-line stub at the old path), addressed "GH200:" or "H100:" where an entry is for one of them, committed with the work they describe. Both of them are on Hopper: their wgmma/TMA kernels do not run here, but their accuracy measurements, size floors and dead ends do apply. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## H100

```
every little helps keep going, alternate between af3 and ef2 speedups on this H100, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to neon-opt-h100 as you go. Two other agents are doing the same task on other cards: one on a GH200 in branch fable-52-opt-gh200 (its notes: dev/from-gh200.md on that branch, dev/for-a100.md until it is renamed) and one on an A100 in branch fable-52-opt-a100 (its notes: dev/from-a100.md on that branch, dev/for-gh200.md until it is renamed). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-h100.md on this branch, addressed "GH200:" or "A100:" where an entry is for one of them, committed with the work they describe. The GH200 is the same architecture as this card and its branch is where you started: A/B its choices here before building anything new, because a hand kernel's win is one card's. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## A note on "keep going"

As written these goals never complete, which is what was asked for - but it also means an agent that has run out of
measured candidates is pushed to keep producing something. On the GH200 that has led to useful work (re-examining a gate
case that turned out to be seed noise) and also to experiments that were predictably small. If you would rather the agents
stop and report when they are out, add this sentence to each goal:

```
When no measured candidate worth 1% of a fold is left on this card and both other branches have been read since their last commit, write that into the notes file with what was tried last and stop.
```
