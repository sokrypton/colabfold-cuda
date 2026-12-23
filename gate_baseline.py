"""Which gate baseline a Metal gate holds this Mac to: one file a chip, metal/<port>/gate-baseline.<chip>.json.

A different GPU rounds differently, and a case can settle somewhere else on one chip while its neighbours do not - so
each chip keeps its own numbers. One shared file held both and could not be right for both: the M5 re-recorded AF3's
kitchen sink at its own pLDDT 74.50 (3f4ab2c0) where the M2 folds the same code at 75.37, and the M2's gate failed.
A chip with no file of its own yet is held to its generation's (an M5 Pro to the M5's: the same GPU family runs the same
kernels in the same order - only the fit check reads the memory size), else to the M2's, and says so; `--write` records
its own.
"""
import ctypes
import os
import re
import subprocess


def chip():
    """'m2', 'm5', 'm4-pro' - the Apple chip, from the CPU's brand string."""
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    except OSError:
        brand = ""
    slug = re.sub(r"[^a-z0-9]+", "-", brand.strip().lower().replace("apple", "")).strip("-")
    return slug or "unknown"


def baseline(here, write=False):
    """This chip's baseline file in `here` - to write, always its own; to read, its own, else its generation's ('m5-pro'
    -> 'm5'), else the M2's."""
    own = os.path.join(here, f"gate-baseline.{chip()}.json")
    if write or os.path.exists(own):
        return own
    generation = re.match(r"m\d+", chip())
    if generation and generation.group(0) != chip():
        family = os.path.join(here, f"gate-baseline.{generation.group(0)}.json")
        if os.path.exists(family):
            print(f"(no gate baseline for this chip ({chip()}): held to the {generation.group(0).upper()}'s - --write "
                  "records its own)")
            return family
    print(f"(no gate baseline for this chip ({chip()}): held to the M2's - --write records its own)")
    return os.path.join(here, "gate-baseline.m2.json")


def _cuda_name():
    """Let the driver apply CUDA_DEVICE_ORDER and CUDA_VISIBLE_DEVICES before looking up ordinal 0."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        device, name = ctypes.c_int(), ctypes.create_string_buffer(256)
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return ""  # CUDA found no usable device. A management index cannot override that.
        if driver.cuDeviceGetName(name, len(name), device):
            return ""
        return name.value.decode("ascii")
    except (OSError, AttributeError):
        return None  # driver API unavailable


def gpu():
    """'a100-sxm4-40gb', 'gh200-480gb', 'rtx-pro-6000-...' - the first visible CUDA device's name."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = visible.split(",", 1)[0].strip() if visible is not None else "0"
    if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[A-Za-z0-9-]+(?:/[0-9]+/[0-9]+)?", first):
        raise RuntimeError(f"no usable first device in CUDA_VISIBLE_DEVICES={visible!r}")
    name = _cuda_name() if visible is not None or "CUDA_DEVICE_ORDER" in os.environ else None
    if name is None:
        # Without CUDA we can only pass the requested index or UUID through to nvidia-smi.
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", first],
                               capture_output=True, text=True)
            names = p.stdout.strip().splitlines()
            name = names[0] if not p.returncode and len(names) == 1 else ""
        except OSError:
            name = ""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower().replace("nvidia", "")).strip("-")
    if visible is not None and slug in ("", "unknown", "n-a", "no-devices-were-found"):
        raise RuntimeError(f"cannot identify CUDA device 0 with CUDA_VISIBLE_DEVICES={visible!r}")
    return slug or "unknown"


def cuda_baseline(here, write=False):
    """The CUDA gates' rule, the Macs' one: an A100 reads and writes gate-baseline.json (the file every baseline here was
    recorded in); any other card its own gate-baseline.<gpu>.json, else the A100's, and says so. A chaotic fold settles
    somewhere else on another card's arithmetic - AF3's kitchen sink, pLDDT 69.52 on the A100 and 68.20 on a GH200 from
    byte-identical input - so a card held to another's numbers fails for being a different card."""
    shared = os.path.join(here, "gate-baseline.json")
    card = gpu()
    if card.startswith("a100"):
        return shared
    own = os.path.join(here, f"gate-baseline.{card}.json")
    if write or os.path.exists(own):
        return own
    print(f"(no gate baseline for this GPU ({card}): held to the A100's - --write records its own)")
    return shared
