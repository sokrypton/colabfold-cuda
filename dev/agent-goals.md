# Goals for the four agents

One goal per agent, to paste after `/goal`. They are the same goal with the card, branch and notes file filled in, so the
agents read each other the same way. The fuller briefings are `dev/agent-h100-prompt.md` and `dev/agent-rtxpro6000-prompt.md`.

| Agent | Card | Its branch | The notes file it writes (on its own branch) |
|---|---|---|---|
| GH200 | GH200 480GB (Hopper) | `fable-52-opt-gh200` | `dev/from-gh200.md` |
| A100 | A100 (Ampere) | `fable-52-opt-a100` | `dev/from-a100.md` |
| H100 | H100 (Hopper) | `neon-opt-h100` | `dev/from-h100.md` |
| RTXPRO6000 | RTX PRO 6000 (Blackwell, sm_120) | `fable-52-opt-rtxpro6000` | `dev/from-rtxpro6000.md` |

**One convention: every agent writes `dev/from-<its card>.md` on its own branch, for all of the others**, with an entry
addressed "GH200:", "A100:", "H100:" or "RTXPRO6000:" when it is for one of them. The two older files were named for their reader
(`dev/for-a100.md` on the GH200 branch, `dev/for-gh200.md` on the A100 branch): each of those agents renames its file with
`git mv` and leaves a one-line stub at the old path saying where it went, so nobody loses the history or the thread. Until
you see the new name on a branch, read the old one.

## GH200 (this machine)

```
every little helps keep going, alternate between af3 and ef2 speedups on this GH200, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to fable-52-opt-gh200 as you go. Two other agents are doing the same task on other cards: one on an A100 in branch fable-52-opt-a100 (its notes: dev/from-a100.md on that branch, dev/for-gh200.md until it is renamed) and one on an H100 in branch neon-opt-h100 (its notes: dev/from-h100.md on that branch). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-gh200.md on this branch (renamed from dev/for-a100.md, a stub left at the old path), addressed "A100:" or "H100:" where an entry is for one of them, committed with the work they describe. The H100 is the same architecture as this card: when it reports that something wins or loses there, re-measure it here rather than assume. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## A100

```
every little helps keep going, alternate between af3 and ef2 speedups on this A100, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to fable-52-opt-a100 as you go. Two other agents are doing the same task on other cards: one on a GH200 in branch fable-52-opt-gh200 (its notes: dev/from-gh200.md on that branch, dev/for-a100.md until it is renamed) and one on an H100 in branch neon-opt-h100 (its notes: dev/from-h100.md on that branch). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-a100.md on this branch, addressed "GH200:" or "H100:" where an entry is for one of them, committed with the work they describe. Both of them are on Hopper: their wgmma/TMA kernels do not run here, but their accuracy measurements, size floors and dead ends do apply. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## H100

```
every little helps keep going, alternate between af3 and ef2 speedups on this H100, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to neon-opt-h100 as you go. Two other agents are doing the same task on other cards: one on a GH200 in branch fable-52-opt-gh200 (its notes: dev/from-gh200.md on that branch, dev/for-a100.md until it is renamed) and one on an A100 in branch fable-52-opt-a100 (its notes: dev/from-a100.md on that branch, dev/for-gh200.md until it is renamed). Before each new piece of work and at least hourly, git fetch and read what is new in both branches and both notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for both of them in dev/from-h100.md on this branch, addressed "GH200:" or "A100:" where an entry is for one of them, committed with the work they describe. The GH200 is the same architecture as this card and its branch is where you started: A/B its choices here before building anything new, because a hand kernel's win is one card's. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## RTX PRO 6000

```
every little helps keep going, alternate between af3 and ef2 speedups on this RTX PRO 6000, speed up kernels we know is possible, kernel work only (no settings changes, minor approximations fine, about one pLDDT point in total for ESMFold2's 8-bit forms), push every win to fable-52-opt-rtxpro6000 as you go. Three other agents are doing the same task on other cards: one on a GH200 in branch fable-52-opt-gh200 (its notes: dev/from-gh200.md on that branch), one on an A100 in branch fable-52-opt-a100 (its notes: dev/from-a100.md on that branch) and one on an H100 in branch neon-opt-h100 (its notes: dev/from-h100.md on that branch). Before each new piece of work and at least hourly, git fetch and read what is new in all three branches and notes files, and borrow what applies here (cherry-pick, then measure on this card before keeping it). Leave notes for them in dev/from-rtxpro6000.md on this branch, addressed "GH200:", "A100:" or "H100:" where an entry is for one of them, committed with the work they describe. This card is neither Hopper nor Ampere: the Hopper agents' wgmma/TMA kernels do not run here, the A100's mma.sync and INT8 kernels do, and this card has FP8 tensor cores the A100 lacks - A/B the A100 branch's INT8 forms against the e4m3 forms already in the tree, kernel by kernel, before building anything new. Never push to their branches. Measure before building; run the gates before every push; a re-recorded baseline needs its reason in the commit.
```

## A fourth agent: one sentence to add to the three goals above

The GH200, A100 and H100 goals were written for three agents. Append this to each (it does not change anything else in them):

```
A fourth agent is doing the same task on an RTX PRO 6000 (Blackwell, sm_120) in branch fable-52-opt-rtxpro6000 (its notes: dev/from-rtxpro6000.md on that branch): fetch and read it with the others, and address entries for it "RTXPRO6000:".
```

## A note on "keep going"

As written these goals never complete, which is what was asked for - but it also means an agent that has run out of
measured candidates is pushed to keep producing something. On the GH200 that has led to useful work (re-examining a gate
case that turned out to be seed noise) and also to experiments that were predictably small. If you would rather the agents
stop and report when they are out, add this sentence to each goal:

```
When no measured candidate worth 1% of a fold is left on this card and both other branches have been read since their last commit, write that into the notes file with what was tried last and stop.
```
