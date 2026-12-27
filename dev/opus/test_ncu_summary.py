"""Synthetic long-form captures. No profiler, device, shell or privileges."""
import csv
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncu_summary import summarize

HEADER = ("ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context", "Stream",
          "Block Size", "Grid Size", "Device", "CC", "Section Name", "Metric Name", "Metric Unit",
          "Metric Value", "Rule Name", "Rule Type", "Rule Description")
A = "void demo::tiledKernel<float, 16, 64>"
B = "void demo::tiledKernel<float, 16, 128>"


def launch(i, name=A, ns="1,000"):
    values = [
        ("gpu__time_duration.sum", "nsecond", ns),
        ("dram__bytes_read.sum", "byte", "1,000,000"),
        ("dram__bytes_write.sum", "byte", "2,000,000"),
        ("lts__t_bytes.sum", "byte", "3,000,000"),
        ("smsp__inst_executed.sum", "inst", "4,620,000"),
        ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", "%", "45.75"),
    ]
    return [[i, 73, "demo", "host", name, 1, 7, "(128, 1, 1)", "(5, 1, 1)",
             "GPU (0)", "9.0", "metrics", *m, "", "", ""] for m in values]


def capture(rows, header=HEADER):
    out = io.StringIO()
    csv.writer(out, quoting=csv.QUOTE_ALL).writerows([["==PROF== synthetic"], header, *rows])
    out.seek(0)
    return out


class SummaryTest(unittest.TestCase):
    def test_six(self):
        self.assertEqual(A[:30], B[:30])
        rows = launch(0) + launch(1, B, "9,000") + launch(2, A, "3,000") + launch(3, "other")
        table, groups, hits, total = summarize(capture(rows))
        self.assertEqual((groups, hits, total), (1, 3, 4))
        self.assertEqual(len(table.splitlines()), 3)
        self.assertIn(A + " n=  2     2.0 us", table)
        self.assertIn(B + " n=  1     9.0 us", table)
        self.assertIn("L2    3.0 MB  inst   4.62 M  tensor 45.8%", table)

    def test_three_opt_in(self):
        rows = launch(0)[:3] + launch(1, A, "3e3")[:3]
        rows[0][12] = "other_metric"
        rows.append(launch(0)[0])
        with self.assertRaises(ValueError):
            summarize(capture(rows))
        table, *stats = summarize(capture(rows), dram_only=True)
        self.assertEqual(table, A + " n=  2     2.0 us  DRAM r/w    1.0/   2.0 MB")
        self.assertEqual(stats, [0, 0, 2])

    def test_unrequested_only_launch(self):
        rows = launch(0) + launch(9)[3:] + launch(2)[:1]
        with self.assertRaises(ValueError) as error:
            summarize(capture(rows), dram_only=True)
        self.assertEqual(str(error.exception),
                         "missing ['dram__bytes_read.sum', 'dram__bytes_write.sum', "
                         "'gpu__time_duration.sum'] for ID 9")
        with self.assertRaisesRegex(ValueError, "ambiguous launch ID at line 13"):
            summarize(capture(rows + [launch(9, B)[3]]), dram_only=True)

    def test_base_ns(self):
        # Fifteen-column export with ns as observed on a Tesla T4.
        rows = launch(0, ns="33,536") + launch(1, B, ns="33,344")
        for row in rows:
            if row[13] == "nsecond":
                row[13] = "ns"
        table, *stats = summarize(capture([r[:15] for r in rows], HEADER[:15]))
        self.assertEqual(stats, [1, 2, 2])
        self.assertIn(A + " n=  1    33.5 us", table)
        self.assertIn(B + " n=  1    33.3 us", table)

    def test_ambiguous_fields(self):
        for alias in ["07", "٧", "7 "]:
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                summarize(capture(launch(7)[:1] + launch(alias)[1:]))
        for name in ["copy ", " copy", "copy\nother"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize(capture(launch(7, name)))

    def test_untrusted_fields(self):
        for col, value in [("Process ID", "99"), ("Device", "GPU (1)"), ("CC", "8.0"),
                           ("Host Name", "elsewhere"), ("Kernel Name", B), ("Stream", "8"),
                           ("ID", ""), ("Metric Unit", "usecond"), ("Metric Unit", "")]:
            rows = launch(0)
            rows[0][HEADER.index(col)] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                summarize(capture(rows), dram_only=True)
        for i, unit in enumerate(["us", "Kbyte", "Mbyte", "byte/s", "cycle", "ratio"]):
            rows = launch(0)
            rows[i][13] = unit
            with self.subTest(unit=unit), self.assertRaises(ValueError):
                summarize(capture(rows))

    def test_header_and_device(self):
        rows = launch(0) + [HEADER] + launch(1)
        with self.assertRaises(ValueError):
            summarize(capture(rows[1:], header=rows[0]))
        for field in ("Device ID", "Device UUID"):
            rows = [r + [i] for i in range(2) for r in launch(i)]
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(capture(rows, HEADER + (field,)))

    def test_sparse_and_permuted_columns(self):
        rows = launch(0) + launch(1, B)
        expected = summarize(capture(rows))
        minimal = ("ID", "Metric Value", "Device", "Metric Unit", "Kernel Name", "Metric Name", "Process ID")
        for header in (minimal, HEADER[:1] + HEADER[:0:-1]):
            projected = [[r[HEADER.index(key)] for key in header] for r in rows]
            self.assertEqual(summarize(capture(projected, header)), expected)
            with self.assertRaisesRegex(ValueError, "incomplete CSV row at line 3"):
                summarize(capture([projected[0][:-1]], header))

        for key, error in (("Device UUID", "mixed device"), ("Stream", "ambiguous launch")):
            sparse = minimal + (key,)
            projected = [[r[HEADER.index(k)] for k in minimal] + ["same"] for r in rows]
            projected[1][-1] = "other"
            with self.assertRaisesRegex(ValueError, error):
                summarize(capture(projected, sparse))

    def test_bad_numbers(self):
        for ns in ["", "NaN", "inf", "-1", "1,23", "2,,000", "1e999", "1e-999", "1+2", "—"]:
            with self.subTest(ns=ns), self.assertRaises(ValueError):
                summarize(capture(launch(0, A, ns)))
        with self.assertRaises(ValueError):
            summarize(capture(launch(0, A, "1e308") + launch(1, A, "1e308")))

    def test_interleaved_metrics(self):
        first, second = launch(20, ns="0"), launch(3, ns="4,000")
        mixed = [row for pair in zip(first, reversed(second)) for row in pair]
        for dram in (False, True):
            self.assertEqual(summarize(capture(mixed), dram), summarize(capture(first + second), dram))
            with self.assertRaisesRegex(ValueError, r"repeated gpu__time_duration[.]sum at line 15"):
                summarize(capture(mixed + [first[0]]), dram)

    def test_ignored_metric_after_other_launch(self):
        # The final L2 metric is unrequested but still belongs to launch 0.
        header = HEADER + ("Device UUID",)
        first = launch(0)
        for key, value, error in [("Metric Name", "", "missing or invalid launch fields"),
                                  ("Device UUID", "other", "mixed device, process or host"),
                                  ("Grid Size", "(6, 1, 1)", "ambiguous launch ID")]:
            rows = [r + ["same"] for r in first[:3] + launch(1, B)[:3] + [first[3]]]
            rows[-1][header.index(key)] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"{error} at line 9$"):
                summarize(capture(rows, header), dram_only=True)

    def test_interleaved_launches_share_identity_only(self):
        first, second = launch(0), launch(1, ns="7,000")
        rows = [r for pair in zip(first, second) for r in pair]
        table, *stats = summarize(capture(rows))
        self.assertIn(A + " n=  2     4.0 us", table)
        self.assertEqual(stats, [0, 0, 2])
        for key, value, error in [("ID", "01", "missing or invalid launch fields"),
                                  ("Process ID", "75", "mixed device, process or host"),
                                  ("Grid Size", "(6, 1, 1)", "ambiguous launch ID")]:
            # Use the same full identity under ID 2 before changing ID 1.
            changed = launch(1)[0]
            changed[HEADER.index(key)] = value
            prefix = launch(2)
            if key == "Grid Size":
                for row in prefix:
                    row[HEADER.index(key)] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error + " at line 21$"):
                summarize(capture(rows + prefix + [changed]))

    def test_many_identities_keep_full_names_and_launch_counts(self):
        rows = [r for i in range(1025) for r in launch(i, f"kernel{i}")[:3]]
        rows.extend(launch(1025, "kernel0", "5,000")[:3])
        rows.extend(launch(1026, "kernel1024", "7,000")[:3])
        table, *stats = summarize(capture(rows), dram_only=True)
        self.assertEqual(stats, [0, 0, 1027])
        self.assertIn("n=  2     3.0 us", table.splitlines()[0])
        self.assertIn("n=  2     4.0 us", table.splitlines()[-1])

    def test_repeated_value_validation(self):
        # An earlier valid value cannot excuse bad grouping or the wrong unit.
        first = launch(0, ns="1000")
        for key, value, error in [("Metric Value", "10,00", "invalid or repeated"),
                                  ("Metric Unit", "byte", "expected ns or nsecond for")]:
            row = launch(1, ns="1000")[0]
            row[HEADER.index(key)] = value
            with self.subTest(key=key), self.assertRaisesRegex(
                    ValueError, error + r" gpu__time_duration[.]sum at line 9$"):
                summarize(capture(first + [row]))

    def test_partial_or_duplicate(self):
        for rows in [[], [HEADER], launch(1)[:-1], launch(1)*2, launch(1)+[[1, "short"]],
                     launch(1)+launch(2, B)[:-1]]:
            with self.assertRaises(ValueError):
                summarize(capture(rows))
        with self.assertRaises(ValueError):
            summarize(capture(launch(0), HEADER+("ID",)))
        with self.assertRaises(csv.Error):
            summarize(io.StringIO(capture(launch(0)).getvalue().split('"45.75"')[0] + '"4'))


if __name__ == "__main__":
    unittest.main()
