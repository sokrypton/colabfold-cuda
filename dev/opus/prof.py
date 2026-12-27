#!/usr/bin/env python3
"""Inspect kernel intervals from an nsys trace.

  nsys profile -o /tmp/p --force-overwrite true --trace=cuda --cuda-graph-trace=node <cmd>
  nsys export --type sqlite -o /tmp/p.sqlite --force-overwrite true /tmp/p.nsys-rep
  dev/opus/prof.py /tmp/p.sqlite [N]             # top N kernels of the estimated last fold
  dev/opus/prof.py /tmp/p.sqlite --seq tok90K 30 # start, end and newly covered time (+us)
  dev/opus/prof.py /tmp/p.sqlite --joint A B     # coverage of two exact short names
  dev/opus/prof.py /tmp/p.sqlite --last-from targetFeatK  # start at the last feature launch
  dev/opus/prof.py /tmp/p.sqlite --window-ns START END  # use known trace timestamps instead

The last fold is estimated from the largest gap in recorded kernel coverage (latest
on ties, whole trace if none). Zero-duration launches count in the selected rows
but cover no time and cannot bound a gap. An internal pause or unequal gaps can fool this heuristic.
Summed durations count overlap. --seq reports only time uncovered by earlier rows,
even those before the displayed sequence. --seq selects the middle match in the
trace or the specified window. Use one GPU and process. The reader checks
deviceId and globalPid when present, across the whole trace or the explicit
window before estimating gaps. Every selected kernel must have a name in
StringIds. All streams are pooled in start order (longest
first on ties). This excludes idle gaps and cannot establish a critical path
or predict the savings from removing a kernel.

--last-from replaces gap selection in all three views. Choose an exact short
name that runs once at the start of each prediction. Keep every launch starting
at or after the final marker, including ties. Earlier launches that overlap the
marker are excluded. Use --window-ns to clip those launches to a time range.
Source and name checks still apply to the whole trace with --last-from.

--joint uses the same fold or window as the top table. Verify the reported
launch counts or pass --window-ns when comparing calls. Span runs from the
first clipped start to the last clipped end, including any gaps between them.
Each value counts a nanosecond at most once, even with simultaneous launches
of the same name. All shapes and template variants sharing a short name are pooled.
Overlap in a trace does not imply simultaneous residency on one SM.
"""
import argparse
import collections
import sqlite3
import sys
from pathlib import Path


def coverage(rows, first):
    # Prefix launches can cover the displayed rows. Only their furthest
    # end matters, even when the immediately preceding launch was shorter.
    end = rows[0][0]
    for i, r in enumerate(rows):
        start, stop = r[0], r[1]
        # Keep the original arithmetic on malformed SQLite values so
        # skipping a prefix cannot suppress a timestamp error.
        if i >= first or not isinstance(start, (int, float)):
            yield i, max(0, start - end), max(0, stop - max(start, end))
        if stop > end:
            end = stop


class JointCoverage:
    """Track the two names and their union in start order."""

    def __init__(self, a, b):
        self.groups = {a: (0, 2), b: (1, 2)}
        self.clear()

    def clear(self):
        self.ends = [None] * 3
        self.prefix = [0] * 3
        self.tail = [[], [], []]

    def add(self, row):
        slots = self.groups.get(row[2])
        if slots is None:
            return
        start, stop = row[0], row[1]
        for i in slots:
            end = self.ends[i]
            if end is None:
                end = self.ends[i] = start
            added = 0
            if stop > end:
                self.ends[i] = stop
                added = stop - (end if end > start else start)
            # Integer prefixes sum exactly. After the first REAL contribution,
            # preserve the original sum() order, including integer zero terms.
            if self.tail[i] or (added > 0 and isinstance(added, float)):
                self.tail[i].append(max(0, added))
            elif added > 0:
                self.prefix[i] += added

    def totals(self):
        return [sum(tail, prefix) for tail, prefix in zip(self.tail, self.prefix)]


def read_intervals(cursor, sources, select_fold, *, top_window, last_from=None, joint=None):
    # Each new marker or largest gap replaces the candidate. Validate even discarded rows.
    rows = []
    short_names = {}
    first = None
    automatic = select_fold and last_from is None
    if top_window:
        agg, cnt = collections.Counter(), {}
    elif automatic:
        starts, stops, names = [], [], []
    pending = covered_end = None

    def add(r):
        nonlocal end
        nm = r[2]
        agg[nm] = agg.get(nm, 0) + (r[1] - r[0])
        cnt[nm] = cnt.get(nm, 0) + 1
        if joint:
            joint.add(r)
        if r[1] > end:
            end = r[1]

    gap = 0
    markers = 0
    missing = False
    deferred = None
    bad_source = len(sources)
    for row in cursor:
        start, stop = row[0], row[1]
        if first is None:
            first = row[6:]
            first_start = start
            end = stop if top_window else None
        if row[6:] != first:
            for i in range(bad_source):
                if row[6 + i] != first[i]:
                    bad_source = i
                    break
        missing = missing or row[2] is None
        if select_fold:
            # Only discard intervals already known to have valid durations.
            # On malformed times, retain the suffix and finish decoding first.
            try:
                if stop < start:
                    select_fold = False
                    top_window = False
                elif last_from is not None:
                    # A marker may sort behind longer launches at the same
                    # timestamp. Commit a start group only once it is complete.
                    if top_window and rows and rows[0][0] != start:
                        if markers:
                            for tied in rows:
                                add(tied)
                        rows.clear()
                    if row[2] == last_from:
                        markers += 1
                        if top_window:
                            first_start, end = (rows[0] if rows else row)[:2]
                            agg.clear()
                            cnt.clear()
                            if joint:
                                joint.clear()
                        elif rows and rows[0][0] != start:
                            keep = len(rows)
                            while keep and rows[keep - 1][0] == start:
                                keep -= 1
                            del rows[:keep]
                elif stop > start:
                    # Only covered intervals bound an idle gap. Still validate
                    # and retain zero-duration launches in the selected suffix.
                    if covered_end is None:
                        covered_end = start
                    distance = start - covered_end
                    if distance > 0 and distance >= gap:
                        gap = distance
                        pending = None
                        if joint:
                            # Empty launches can extend the span, but only
                            # covered_end participates in the gap decision.
                            first_start, end = start, stop
                            if cnt:
                                agg.clear()
                                cnt.clear()
                                joint.clear()
                        elif names:
                            starts.clear()
                            stops.clear()
                            names.clear()
                    if stop > covered_end:
                        covered_end = stop
                if automatic and select_fold:
                    # Delay one row so successive gaps can replace a singleton
                    # without filling and clearing the buffers or counters.
                    if pending is not None:
                        if joint:
                            add(pending)
                        else:
                            starts.append(pending[0])
                            stops.append(pending[1])
                            names.append(pending[2])
                    pending = row
                    continue
            except TypeError as exc:
                deferred = exc
                select_fold = False
                top_window = False
        elif top_window:
            # No gap can discard a window prefix. Keep the suffix on malformed
            # times so decoding and source/name checks still take precedence.
            if not isinstance(start, (int, float)) or not isinstance(stop, (int, float)) or stop < start:
                top_window = False
            else:
                add(row)
                continue
        # Source IDs are checked above. Retain just the six display fields
        # and share repeated kernel names without indexing an unbounded trace.
        nm = row[2]
        if isinstance(nm, str):
            if len(short_names) < 1024:
                nm = short_names.setdefault(nm, nm)
            else:
                nm = short_names.get(nm, nm)
        rows.append((start, stop, nm, row[3], row[4], row[5]))
    if first is None:
        sys.exit("no kernel intervals found")
    # A different source can bridge a gap, even if the last group has only one.
    for i, key in enumerate(sources):
        if first[i] is None or i == bad_source:
            sys.exit(f"expected one non-null {key} in selected kernel intervals")
    if missing:
        sys.exit("kernel shortName missing from StringIds in selected intervals")
    if not select_fold and any(r[1] < r[0] for r in rows):
        sys.exit("kernel end precedes start")
    if deferred is not None:
        raise deferred
    if last_from is not None and not markers:
        sys.exit("no kernel named " + last_from)
    if automatic and joint:
        add(pending)
    elif automatic:
        starts.append(pending[0])
        stops.append(pending[1])
        names.append(pending[2])
        # Only the surviving suffix needs counts. Empty launches can still
        # extend its span beyond the end of positive-duration coverage.
        agg = collections.Counter()
        for nm, lo, hi in zip(names, starts, stops):
            agg[nm] = agg.get(nm, 0) + (hi - lo)
        return rows, gap, markers, (starts[0], max(stops), agg, collections.Counter(names))
    if top_window and last_from is not None:
        for tied in rows:
            add(tied)
        rows.clear()
    return rows, gap, markers, (first_start, end, agg, cnt) if top_window else None


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("trace", type=Path)
parser.add_argument("top", type=int, nargs="?", default=30)
view = parser.add_mutually_exclusive_group()
view.add_argument("--seq", nargs="+", metavar="NAME", help="show a sequence around NAME (optional count after NAME)")
view.add_argument("--joint", nargs=2, metavar=("A", "B"), help="report overlap and union of A and B in ns")
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--window-ns", type=int, nargs=2, metavar=("START", "END"),
                       help="clip intervals to [START, END) in trace nanoseconds and skip gap selection")
selection.add_argument("--last-from", metavar="NAME", help="start at the final launch of this exact short name")
args = parser.parse_args()
if args.top < 1:
    parser.error("expected a positive kernel count")
query = " from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on k.shortName=s.id "
limits = ()
times = "k.start, k.end"
if args.window_ns:
    lo, hi = args.window_ns
    if not 0 <= lo < hi < 2**63:
        parser.error("expected 0 <= START < END in trace nanoseconds")
    times = "max(k.start, ?), min(k.end, ?)"
    query += "where k.end > ? and k.start < ? "
    limits = (lo, hi, lo, hi)
db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
columns = {r[1].lower() for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
sources = [key for key in ("deviceId", "globalPid") if key.lower() in columns]
ids = "".join(",k." + key for key in sources)
cursor = db.execute("select " + times + ", s.value,k.gridX,k.gridY,k.gridZ" + ids + query +
                    "order by 1, 2 desc,k.shortName,k.gridX,k.gridY,k.gridZ", limits)
joint = JointCoverage(*args.joint) if args.joint else None
top_window = not args.seq and (args.window_ns is not None or args.last_from is not None or joint is not None)
try:
    select_fold = args.last_from is not None or not (args.seq or args.window_ns)
    rows, gap, markers, totals = read_intervals(
        cursor, sources, select_fold, last_from=args.last_from,
        top_window=top_window, joint=joint)
finally:
    db.close()
if args.seq:
    if len(args.seq) > 2 or (len(args.seq) == 2 and (not args.seq[1].isdecimal() or int(args.seq[1]) < 1)):
        parser.error("expected --seq NAME [COUNT]")
    name, n = args.seq[0], int(args.seq[1]) if len(args.seq) == 2 else 30
    idx = [i for i, r in enumerate(rows) if r[2] == name]
    if not idx:
        sys.exit("no kernel named " + name)
    i = idx[len(idx) // 2]
    first = max(0, i - 2)
    t0 = rows[first][0]
    for j, _, added in coverage(rows, first):
        if j >= i + n:
            break
        r = rows[j]
        print("%9.1f %9.1f +%6.1f  %-34s %s" % (
            (r[0] - t0) / 1e3, (r[1] - t0) / 1e3, added / 1e3, r[2], r[3:6]))
    sys.exit()
if args.window_ns:
    label, reason = "window", "clipped to %d..%d ns" % (lo, hi)
elif args.last_from is not None:
    label, reason = "last fold", f"last of {markers} {args.last_from!r} launches at {totals[0]} ns"
else:
    label, reason = "last fold", "estimated after largest gap" if gap else "no gap, whole trace"
start, end, agg, cnt = totals
if args.joint:
    a, b = args.joint
    if a == b:
        parser.error("expected two distinct kernel names")
    for name in (a, b):
        if name not in cnt:
            sys.exit("no kernel named " + name + " in " + label)
    reason += f", kernel range [{start}, {end}) ns, A={a!r} x {cnt[a]}, B={b!r} x {cnt[b]}"

print("%s: span %.1f ms, kernel sum %.1f ms (%s)" % (label, (end - start) / 1e6, sum(agg.values()) / 1e6, reason))
if args.joint:
    left, right, both = joint.totals()
    print(f"joint ns: A={left} B={right} overlap={left + right - both} union={both}")
    sys.exit()
for nm, v in agg.most_common(args.top):
    print("%8.1f ms %7d  %8.2f us  %s" % (v / 1e6, cnt[nm], v / (1000 * cnt[nm]), nm))
