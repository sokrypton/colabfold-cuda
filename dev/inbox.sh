#!/bin/bash
# dev/inbox.sh <me> [--peek] - what the other agents have said since this clone last looked.
#   <me>: gh200 | a100 | h100 | rtxpro6000
# Fetches every agent branch, then for each of the OTHER agents prints
#   1. its new commits since the last look (hash, time, subject),
#   2. the lines addressed to <me> in what it added to its notes file ("GH200:", "All:", "Both", a 🔴),
#   3. everything else it added to its notes file.
# The last commit looked at is kept a branch in .git/agent-inbox/, so nothing depends on anyone's memory of a hash;
# --peek shows without moving the marker. Run it before each piece of work, before each push, and never more than
# twenty minutes apart (dev/agent-goals.md).
set -u
me=${1:?usage: dev/inbox.sh <gh200|a100|h100|rtxpro6000> [--peek]}; peek=${2:-}
declare -A BRANCH=( [gh200]=fable-52-opt-gh200 [a100]=fable-52-opt-a100 [h100]=neon-opt-h100 [rtxpro6000]=fable-52-opt-rtxpro6000 )
declare -A TAG=( [gh200]=GH200 [a100]=A100 [h100]=H100 [rtxpro6000]=RTXPRO6000 )
[ -n "${BRANCH[$me]:-}" ] || { echo "unknown agent: $me"; exit 2; }
cd "$(git rev-parse --show-toplevel)" || exit 2
state=$(git rev-parse --git-dir)/agent-inbox; mkdir -p "$state"     # (--git-dir: in a worktree .git is a file - the A100 agent's fix, 6192bf9)
git fetch -q origin "+refs/heads/*:refs/remotes/origin/*" || { echo "FETCH FAILED - nothing below is current"; exit 1; }
echo "inbox for ${TAG[$me]} at $(date '+%H:%M')"
for other in gh200 a100 h100 rtxpro6000; do
  [ "$other" = "$me" ] && continue
  b=${BRANCH[$other]}; notes=dev/from-$other.md; tip=$(git rev-parse -q --verify "origin/$b") || { echo "== ${TAG[$other]}: no branch $b"; continue; }
  last=$(cat "$state/$b" 2>/dev/null || true)
  if [ -z "$last" ] || ! git cat-file -e "$last" 2>/dev/null; then last=$(git merge-base HEAD "$tip"); fi
  n=$(git rev-list --count "$last..$tip")
  echo "== ${TAG[$other]} ($b): $n new commit(s), tip $(git log -1 --format='%h %ad' --date=format:'%H:%M' "$tip")"
  if [ "$n" -gt 0 ]; then
    git log --reverse --format='   %h %ad %s' --date=format:'%H:%M' "$last..$tip" | cut -c1-200
    added=$(git diff "$last" "$tip" -- "$notes" 2>/dev/null | grep '^+' | grep -v '^+++' | sed 's/^+//')
    if [ -n "$added" ]; then
      mine=$(printf '%s\n' "$added" | grep -nE "${TAG[$me]}|(^|[^A-Za-z])All[:,) ]|Both[:,]|everyone|🔴" || true)
      if [ -n "$mine" ]; then echo "   -- addressed to ${TAG[$me]}, to all, or urgent (line: text):"; printf '%s\n' "$mine" | sed 's/^/   /'; fi
      echo "   -- everything added to $notes:"; printf '%s\n' "$added" | sed 's/^/   | /'
    fi
    [ "$peek" = "--peek" ] || echo "$tip" > "$state/$b"
  fi
done
