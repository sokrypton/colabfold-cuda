"""Regression cases for coverage and interface lookup versions."""
import unittest

if __package__:
    from . import foldbench_eval as fb
else:
    import foldbench_eval as fb


class CoverageTests(unittest.TestCase):
    def test_missing_interface_stays_missing_across_samples_and_seeds(self):
        refs = [
            dict(pdb_id="p", seed="7", sample="0", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="2", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="1", ranking_score=".9"),
            dict(pdb_id="q", seed="1", sample="0", ranking_score="nan"),
        ]
        best, missing = fb.top_samples(refs)
        self.assertEqual(best, {"p": (6, 1)})
        self.assertEqual(missing, ["q"])
        rows = [dict(r, interface_chain_id_2="B", dockq_score="0.9") for r in refs]
        rows[2].update(sample="1.0", dockq_score="")
        rows.append(dict(rows[2], interface_chain_id_2="C", dockq_score="0.5"))
        self.assertEqual(list(fb.top_rows(rows, best)), [rows[2], rows[4]])

    def test_distinct_large_ids_and_conflicting_ranks(self):
        a = dict(pdb_id="p", seed="9007199254740992", sample="0", ranking_score="0.1")
        b = dict(a, seed="9007199254740993", ranking_score="0.9")
        best, _ = fb.top_samples([a, b])
        self.assertEqual(list(fb.top_rows([a, b], best)), [b])
        with self.assertRaisesRegex(ValueError, "conflicting ranking_score"):
            fb.top_samples([a, dict(a, ranking_score="0.3")])


if __name__ == "__main__":
    unittest.main()
