import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "target" / "release" / "srcrender.exe"
REF = ROOT / "check" / "ref"
OUT = ROOT / "check" / "out"
SIZE = "1920,1080"
FRAMES = "300"

CASES = [
    ("construct", "gm_construct", []),
    ("citygateway", "gm_citygateway", []),
    ("prewar_dock", "gm_prewar_dock", []),
    ("citygateway_moved", "gm_citygateway", ["--move-light", "3,700,-250,-560", "--move-light", "5,5000,5000,-704"]),
    ("construct_dynamic", "gm_construct", ["--mode", "2"]),
    ("citygateway_exact", "gm_citygateway", ["--mode", "2", "--exact-lights"]),
    ("citygateway_gi", "gm_citygateway", ["--mode", "2", "--gi"]),
]

GI_PAIRS = []


def render(case, dest):
    name, mp, extra = case
    png = dest / f"{name}.png"
    cmd = [str(EXE), mp, "--size", SIZE, "--frames", FRAMES, "--shot", str(png), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    log = r.stdout + r.stderr
    m = re.search(r"frames in ([\d.]+) ms/frame", log)
    if r.returncode != 0 or not png.exists() or not m:
        tail = "\n".join(log.strip().splitlines()[-8:])
        raise RuntimeError(f"{name}: render failed (exit {r.returncode})\n{tail}")
    return float(m.group(1))


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)


def diff(a, b):
    d = np.abs(a - b)
    return float(d.mean()), float((d.max(axis=2) > 24).mean() * 100.0), d


def heat(d, path):
    m = np.clip(d.max(axis=2) * 4.0, 0, 255).astype(np.uint8)
    Image.fromarray(m).save(path)


def warmup(dest):
    render((CASES[0][0] + "_warmup", CASES[0][1], ["--frames", "30"]), dest)
    (dest / f"{CASES[0][0]}_warmup.png").unlink()


def make_ref():
    REF.mkdir(parents=True, exist_ok=True)
    tmp = REF / "again"
    tmp.mkdir(exist_ok=True)
    warmup(tmp)
    meta = {}
    for case in CASES:
        name = case[0]
        ms = render(case, REF)
        ms2 = render(case, tmp)
        mean, big, _ = diff(load(REF / f"{name}.png"), load(tmp / f"{name}.png"))
        meta[name] = {"ms": min(ms, ms2), "noise_mean": mean, "noise_big": big}
        print(f"{name:18} {min(ms, ms2):6.2f} ms   run-to-run noise mean {mean:.3f}  big {big:.3f}%")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    (REF / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"refs saved to {REF}")


def check(only):
    meta = json.loads((REF / "meta.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    warmup(OUT)
    fails = 0
    rows = []
    for case in CASES:
        name = case[0]
        if only and not any(o in name for o in only):
            continue
        ms = render(case, OUT)
        ref = meta[name]
        mean, big, d = diff(load(REF / f"{name}.png"), load(OUT / f"{name}.png"))
        lim_mean = max(0.5, ref["noise_mean"] * 3.0)
        lim_big = max(0.2, ref["noise_big"] * 3.0)
        slow = ms > ref["ms"] * 1.15 + 0.3
        bad = mean > lim_mean or big > lim_big
        if bad:
            heat(d, OUT / f"{name}_diff.png")
            fails += 1
        tag = "FAIL" if bad else ("SLOW" if slow else "ok")
        rows.append(f"{tag:4} {name:18} img mean {mean:6.3f} (lim {lim_mean:.2f})  big {big:6.3f}% (lim {lim_big:.2f})  {ms:6.2f} ms (ref {ref['ms']:.2f})")
        print(rows[-1], flush=True)
    for gi, base in GI_PAIRS:
        a, b = OUT / f"{gi}.png", OUT / f"{base}.png"
        if a.exists() and b.exists():
            mean, big, d = diff(load(a), load(b))
            heat(d, OUT / f"{gi}_vs_bake.png")
            print(f"info {gi:18} vs bake: mean {mean:6.3f}  big {big:6.3f}%")
    print(f"{fails} failed, diffs in {OUT}" if fails else "all match the refs")
    return 1 if fails else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "ref":
        make_ref()
    else:
        sys.exit(check(args))
