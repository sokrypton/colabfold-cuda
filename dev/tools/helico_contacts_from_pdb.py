"""A three-state contact file for cf-af3 --model=helico from a crystal chain (af3/gate.py's helico-5caj-contacts).

    python3 dev/tools/helico_contacts_from_pdb.py <pdb> <chain> > fixtures/<name>.contacts

Residues numbered as af3/gate.py's chain_sequence reads the chain (each CA'd residue once, in file order, from 1).
A pair at least 6 apart is listed `present` when its CB atoms (CA for glycine) are within 8 A; nothing else is
listed, so every other pair is UNKNOWN - a predictor's list (the deployment path), here a perfect one.
"""
import math, sys


def contacts_from_pdb(pdb, chain):
    order, seen, atoms = [], set(), {}
    with open(pdb) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")) or line[21] != chain:
                continue
            key, raw = line[22:27], line[12:16]
            if raw == " CA ":
                if key not in seen:
                    seen.add(key); order.append(key)
                atoms.setdefault(key, {}).setdefault("CA", (float(line[30:38]), float(line[38:46]), float(line[46:54])))
            elif raw == " CB ":
                atoms.setdefault(key, {}).setdefault("CB", (float(line[30:38]), float(line[38:46]), float(line[46:54])))
    rep = [atoms[k].get("CB", atoms[k]["CA"]) for k in order]
    n = len(rep)
    pairs = [(i + 1, j + 1) for i in range(n) for j in range(i + 6, n) if math.dist(rep[i], rep[j]) < 8.0]
    return n, pairs


def main():
    pdb, chain = sys.argv[1], sys.argv[2]
    n, pairs = contacts_from_pdb(pdb, chain)
    print("# %s chain %s: %d residues; CB (CA for Gly) within 8 A and |i - j| >= 6, present - every other pair unknown" % (pdb.split("/")[-1], chain, n))
    for i, j in pairs:
        print("%d %d" % (i, j))


if __name__ == "__main__":
    main()
