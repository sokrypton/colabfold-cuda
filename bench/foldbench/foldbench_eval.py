"""FoldBench's evaluate.py with one correction: which DockQ belongs to an interface. Started by score.py, inside FoldBench's folder.

OpenStructure lists an interface as (reference chain, reference chain, model chain, model chain). FoldBench at 4273f68 looked for the two
reference chains among all four names and kept the last hit, so in a complex of several chains an interface could be given another one's
score. FoldBench corrected it on December 7, 2026 (commit 9eb9e9a1, its issue #21); this is that correction alone, so that the rest of
the evaluation stays what the older scores were made with. score.py writes LOOKUP to <run>/eval/lookup.txt."""
import importlib
import json
import os
import runpy
import sys

LOOKUP = "reference pair (FoldBench 9eb9e9a1)"


def get_structure_value(output_path, native_chain_id_1, native_chain_id_2):
    dockq = irmsd = lrmsd = None
    try:
        with open(output_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"FileNotFoundError: {output_path}")
        return (None,) * 8
    for i, names in enumerate(data["dockq_interfaces"]):
        if set(names[:2]) == {native_chain_id_1, native_chain_id_2}:
            dockq, irmsd, lrmsd = data["dockq"][i], data["irmsd"][i], data["lrmsd"][i]
            break
    return dockq, irmsd, lrmsd, len(data["dockq"]), data["lddt"], data["tm_score"], data["oligo_gdtts"], data["rmsd"]


if __name__ == "__main__":
    sys.path[0] = os.getcwd()
    ost = importlib.import_module("evaluation.eval_by_ost")      # (the module: the package names a function the same)
    if not callable(getattr(ost, "get_structure_value", None)):
        sys.exit("evaluation/eval_by_ost.py has no get_structure_value: not the FoldBench this kit was made for")
    ost.get_structure_value = get_structure_value
    sys.argv = ["evaluate.py", *sys.argv[1:]]
    runpy.run_path("evaluate.py", run_name="__main__")
