import os
import tempfile
import unittest

import helico_contacts_from_pdb as hc


class HelicoContactsTests(unittest.TestCase):
    def test_ignores_calcium_ion_and_handles_cb_before_ca(self):
        # 7 residues in chain A plus a calcium ion ("CA  " in cols 13-16) on chain A.
        # Residue 1 has CB before CA and is within 8 A of residue 7's CB (0,0,0 vs 5,0,0),
        # while residue 1's CA is far away (20,0,0) so dropping CB loses the (1, 7) contact.
        lines = [
            "ATOM      1  CB  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      2  CA  ALA A   1      20.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      3  CA  GLY A   2      30.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      4  CA  GLY A   3      40.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      5  CA  GLY A   4      50.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      6  CA  GLY A   5      60.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      7  CA  GLY A   6      70.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      8  CA  ALA A   7      25.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      9  CB  ALA A   7       5.000   0.000   0.000  1.00 20.00           C\n",
            "HETATM   10 CA    CA A 301       1.000   0.000   0.000  1.00 20.00          CA\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pdb = os.path.join(tmp, "test.pdb")
            with open(pdb, "w") as f:
                f.writelines(lines)
            n, pairs = hc.contacts_from_pdb(pdb, "A")
            self.assertEqual(n, 7)
            self.assertEqual(pairs, [(1, 7)])


if __name__ == "__main__":
    unittest.main()
