"""Summarize one saved Nsight Compute long-form CSV (--csv --print-units base).

Require the six ncuwarm.sh metrics or select --dram-only for duration and
DRAM read/write. Validate the entire capture before printing full names.
The caller must check the capture exit code and expected launch count.
"""
import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from operator import itemgetter

METRICS = (
    ("gpu__time_duration.sum", ("ns", "nsecond")),
    ("dram__bytes_read.sum", ("byte",)),
    ("dram__bytes_write.sum", ("byte",)),
    ("lts__t_bytes.sum", ("byte",)),
    ("smsp__inst_executed.sum", ("inst",)),
    ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", ("%",)),
)
REQUIRED = {"ID", "Process ID", "Device", "Kernel Name", "Metric Name", "Metric Value", "Metric Unit"}
IDENTIFIER = re.compile(r"0|[1-9][0-9]*")
NUMBER = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?")


def summarize(stream, dram_only=False):
    metrics = METRICS[:3] if dram_only else METRICS
    slots = {name: (i, units) for i, (name, units) in enumerate(metrics)}
    empty = (None,) * len(metrics)
    rows = csv.reader(stream, strict=True)
    for header in rows:
        if header and header[0] == "ID":
            break
        if len(header) > 1 and header[0].isdecimal():
            raise ValueError(f"data before header at line {rows.line_num}")
    else:
        raise ValueError("missing NCU CSV header")
    if len(set(header)) != len(header) or not REQUIRED.issubset(header):
        raise ValueError("expected one long-form NCU header with process, device and metric units")

    # Resolve column positions once. Missing optional fields read the trailing
    # None below, keeping the same origin and launch tuples for sparse exports.
    positions = {key: i for i, key in enumerate(header)}

    def fields(*keys):
        return itemgetter(*(positions.get(key, len(header)) for key in keys))

    read_metric = fields("ID", "Process ID", "Device", "Metric Name", "Metric Unit", "Metric Value")
    read_origin = fields("Process ID", "Process Name", "Host Name", "Device", "Device ID", "Device UUID", "CC")
    read_identity = fields("Kernel Name", "Context", "Stream", "Block Size", "Grid Size")
    launches = {}
    identities = {}
    parsed_values = {}
    source = None
    for row in rows:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"incomplete CSV row at line {rows.line_num}")
        row.append(None)
        launch_id, pid, device, metric, unit, value = read_metric(row)
        if not metric:
            raise ValueError(f"missing or invalid launch fields at line {rows.line_num}")
        identity = read_identity(row)
        origin = read_origin(row)
        mixed_source = source is not None and origin != source
        previous, values = launches.get(launch_id, (None, None))
        # A known ID with unchanged origin and identity already passed validation.
        # For any mismatch, invalid fields take precedence over source and ID errors.
        if mixed_source or identity != previous:
            known = identities.get(identity)
            name = identity[0]
            valid_name = known is not None or (name and name == name.strip() and name.isprintable())
            if (not IDENTIFIER.fullmatch(launch_id) or not IDENTIFIER.fullmatch(pid)
                    or not device.strip() or not valid_name):
                raise ValueError(f"missing or invalid launch fields at line {rows.line_num}")
            if mixed_source:
                raise ValueError(f"mixed device, process or host at line {rows.line_num}")
            if previous is not None:
                raise ValueError(f"ambiguous launch ID at line {rows.line_num}")
            source = origin
            # Replayed kernels often have identical names, streams and shapes.
            # Share only validated tuples. Metric slots still belong to each ID.
            if known is not None:
                identity = known
            elif len(identities) < 1024:
                identities[identity] = identity
            values = []
            launches[launch_id] = (identity, values)
        slot = slots.get(metric)
        if slot is None:
            continue
        # Unrequested metrics still participate in identity checks.
        if not values:
            values.extend(empty)
        i, units = slot
        if unit not in units:
            raise ValueError(f"expected {' or '.join(units)} for {metric} at line {rows.line_num}")
        # Only exact, validated spellings can share a number across metrics.
        number = parsed_values.get(value)
        if (number is None and not NUMBER.fullmatch(value)) or values[i] is not None:
            raise ValueError(f"invalid or repeated {metric} at line {rows.line_num}")
        if number is None:
            number = float(value.replace(",", ""))
            if not math.isfinite(number) or (number == 0 and re.search("[1-9]", value.lower().split("e")[0])):
                raise ValueError(f"out-of-range {metric} at line {rows.line_num}")
            if len(parsed_values) < 256 and len(value) <= 32:
                parsed_values[value] = number
        values[i] = number

    if not launches:
        raise ValueError("no launches")
    kernels = defaultdict(list)
    for launch, (identity, values) in launches.items():
        values = values or empty
        if None in values:
            missing = sorted(name for i, (name, _) in enumerate(metrics) if values[i] is None)
            raise ValueError(f"missing {missing} for ID {launch}")
        kernels[identity[0]].append(values)

    prefixes = defaultdict(list)
    lines = []
    for name, group in kernels.items():
        prefixes[name[:30]].append(len(group))
        means = [sum(m[i] for m in group) / len(group) for i in range(len(metrics))]
        if not all(map(math.isfinite, means)):
            raise ValueError("metric sum overflow")
        ns, read, write = means[:3]
        line = "%-30s n=%3d %7.1f us  DRAM r/w %6.1f/%6.1f MB" % (
            name, len(group), ns / 1e3, read / 1e6, write / 1e6)
        if not dram_only:
            l2, inst, tensor = means[3:]
            line += "  L2 %6.1f MB  inst %6.2f M  tensor %4.1f%%" % (l2 / 1e6, inst / 1e6, tensor)
        lines.append(line)
    collisions = [sum(counts) for counts in prefixes.values() if len(counts) > 1]
    return "\n".join(lines), len(collisions), sum(collisions), len(launches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file")
    parser.add_argument("--dram-only", action="store_true", help="require only duration and DRAM read/write bytes")
    args = parser.parse_args()
    try:
        with open(args.csv_file, encoding="utf-8-sig", newline="") as f:
            table, groups, affected, total = summarize(f, args.dram_only)
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(f"ncu_summary: {exc}")
    if groups:
        group = "group" if groups == 1 else "groups"
        print(f"30-character prefix collisions affect {affected}/{total} launches in {groups} {group}", file=sys.stderr)
    print(table)


if __name__ == "__main__":
    main()
