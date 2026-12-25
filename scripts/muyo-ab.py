#!/usr/bin/env python3
"""A/B: one stage, camera and size through the wgpu renderer and the Muyo backend, side by side.

    scripts/muyo-ab.py [--out DIR] [--stage STAGE] [--size WxH] [--camera EX,EY,EZ,FX,FY,FZ] [--fov DEG]
                       [--wgpu-args "WORDS"] [--name NAME]

Runs `target/release/viewer` twice with the same stage, size and camera:

    viewer STAGE --screenshot DIR/NAME-wgpu.png --size WxH [camera]      (the shipping wgpu renderer)
    viewer STAGE --muyo --screenshot DIR/NAME-muyo.png --size WxH [camera]   (the Muyo backend)

writes DIR/NAME-ab.png (the two images side by side, each labelled) and prints the numbers that make a comparison
objective: each image's mean colour, the mean absolute channel difference and the share of pixels that agree within
24/255, plus each run's own stats line. `RBR_DATA` must be set (and `RERBR_MUYO_DLL` if `rerbr_muyo.dll` is not in
`build/muyo-native-vs2/bin`). The camera defaults to the stage's start pose in both backends; `--camera` uses the
viewer's `ex,ey,ez,fx,fy,fz` (stage space, y up). `--wgpu-args` appends words to the wgpu run only, for example
`--wgpu-args "--no-relight"` to draw the game look the Muyo slice currently targets, or `--wgpu-args "--fog off"`.
Both runs are independent processes with their own GPU device.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_size(text):
    width, height = text.lower().split("x")
    return int(width), int(height)


def run(cmd, label):
    """Runs one viewer command; returns (exit code, captured output lines)."""
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = result.stdout.splitlines()
    interesting = [line for line in lines if line.startswith("viewer:") or "muyo" in line.lower()]
    print("== %s: exit %d" % (label, result.returncode))
    for line in interesting[-12:]:
        print("   " + line)
    if result.returncode != 0:
        print("   --- full tail ---")
        for line in lines[-24:]:
            print("   " + line)
    return result.returncode, lines


def mean_colour(image):
    """The mean RGB of an image (0..255), sampled on a grid."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    pixels = rgb.load()
    total = [0, 0, 0]
    count = 0
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            pixel = pixels[x, y]
            total[0] += pixel[0]
            total[1] += pixel[1]
            total[2] += pixel[2]
            count += 1
    return [value / count for value in total]


def compare(a, b, tolerance=24):
    """Mean absolute channel difference and the share of pixels that agree within `tolerance`."""
    pa, pb = a.convert("RGB").load(), b.convert("RGB").load()
    width, height = a.size
    total = 0
    agree = 0
    count = 0
    for y in range(0, height, 2):
        for x in range(0, width, 2):
            ca, cb = pa[x, y], pb[x, y]
            worst = max(abs(ca[i] - cb[i]) for i in range(3))
            total += worst
            agree += worst <= tolerance
            count += 1
    return total / count, agree / count


def sheet(left, right, left_label, right_label):
    """The two images side by side under a header band with their labels."""
    width, height = left.size
    band = 34
    result = Image.new("RGB", (width * 2 + 2, height + band), (24, 26, 30))
    result.paste(left.convert("RGB"), (0, band))
    result.paste(right.convert("RGB"), (width + 2, band))
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=20)
    draw.text((10, 6), left_label, fill=(235, 235, 235), font=font)
    draw.text((width + 12, 6), right_label, fill=(235, 235, 235), font=font)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="build/muyo-ab", help="output folder (default build/muyo-ab)")
    parser.add_argument("--stage", default="track-10_O", help="stage name (default track-10_O)")
    parser.add_argument("--size", default="1280x720", type=parse_size, help="WxH (default 1280x720)")
    parser.add_argument("--camera", default=None, help="ex,ey,ez,fx,fy,fz (default: the stage's start pose)")
    parser.add_argument("--fov", default=None, help="horizontal field of view, degrees (default 50)")
    parser.add_argument("--wgpu-args", default="", help="extra arguments for the wgpu run only")
    parser.add_argument("--name", default=None, help="output stem (default the stage name)")
    parser.add_argument("--timeout", default=300, type=int, help="seconds a run may take (default 300)")
    options = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    viewer = root / "target" / "release" / ("viewer.exe" if sys.platform == "win32" else "viewer")
    if not viewer.is_file():
        sys.exit("muyo-ab: no viewer at %s (cargo build --release --features rbr-input/sdl-static -p rbr-render "
                 "--bin viewer)" % viewer)
    out = Path(options.out)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)
    name = options.name or options.stage.replace("/", "_").replace("\\", "_")
    size = "%dx%d" % options.size
    camera = ["--camera", options.camera] if options.camera else []
    fov = ["--fov", options.fov] if options.fov else []

    wgpu_png = out / ("%s-wgpu.png" % name)
    muyo_png = out / ("%s-muyo.png" % name)
    ab_png = out / ("%s-ab.png" % name)

    wgpu_cmd = [str(viewer), options.stage, "--screenshot", str(wgpu_png), "--size", size] + camera + fov
    wgpu_cmd += options.wgpu_args.split()
    muyo_cmd = [str(viewer), options.stage, "--muyo", "--screenshot", str(muyo_png), "--size", size] + camera + fov

    wgpu_code, _ = run(wgpu_cmd, "wgpu")
    muyo_code, _ = run(muyo_cmd, "muyo")
    if wgpu_code != 0 or muyo_code != 0:
        sys.exit("muyo-ab: %s failed" % ("wgpu" if wgpu_code != 0 else "muyo"))

    left = Image.open(wgpu_png)
    right = Image.open(muyo_png)
    if left.size != right.size:
        sys.exit("muyo-ab: size mismatch: wgpu %s, muyo %s" % (left.size, right.size))
    worst, agree = compare(left, right)
    left_mean, right_mean = mean_colour(left), mean_colour(right)
    sheet(left, right, "wgpu / %s %s" % (options.stage, size), "Muyo backend / %s %s" % (options.stage, size)).save(ab_png)
    print("== A/B %s %s" % (options.stage, size))
    print("   wgpu mean RGB (%.1f, %.1f, %.1f); Muyo mean RGB (%.1f, %.1f, %.1f)" % (*left_mean, *right_mean))
    print("   mean absolute channel difference %.1f/255; pixels agreeing within 24/255: %.1f%%" % (worst, 100 * agree))
    print("   wrote %s" % ab_png)


if __name__ == "__main__":
    main()
