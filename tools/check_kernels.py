#!/usr/bin/env python3
"""Kernel register-spill gate for the built HIP objects.

Reads the AMDGPU code-object metadata (what the compiler actually emitted)
from each object's .hip_fatbin: VGPR/SGPR counts, VGPR/SGPR spill counts,
private (scratch) segment and LDS per kernel. No recompile.

    tools/check_kernels.py kernels/*.o                 # report
    tools/check_kernels.py --strict kernels/*.o        # gate against baseline
    tools/check_kernels.py --write-baseline kernels/*.o

A kernel spills when vgpr_spill_count or sgpr_spill_count is non-zero.
Scratch without a spill count (a private array the compiler could not keep
in registers) is listed separately. The baseline holds the accepted set per
GPU target; --strict fails on a spilling kernel that is not in it, and on a
baselined kernel whose spill or scratch grew. Fix a kernel, rerun with
--write-baseline, and the next run allows one fewer.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASELINE = os.path.join(ROOT, "tools", "kernel_baseline.json")
FIELDS = ("vgpr_count", "sgpr_count", "agpr_count", "vgpr_spill_count",
          "sgpr_spill_count", "private_segment_fixed_size",
          "group_segment_fixed_size", "wavefront_size",
          "max_flat_workgroup_size")
GROWTH = ("vgpr_spill_count", "sgpr_spill_count",
          "private_segment_fixed_size")


def llvm_tool(name):
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    path = os.path.join(rocm, "llvm", "bin", name)
    return path if os.path.exists(path) else name


def run(args):
    return subprocess.run(args, check=True, capture_output=True,
                          text=True).stdout


def code_objects(obj, workdir):
    fat = os.path.join(workdir, "fat.bin")
    if os.path.exists(fat):
        os.remove(fat)
    subprocess.run([llvm_tool("llvm-objcopy"),
                    "--dump-section", f".hip_fatbin={fat}", obj, os.devnull],
                   check=True, capture_output=True)
    targets = [t for t in run([llvm_tool("clang-offload-bundler"), "--list",
                               "--type=o", f"--input={fat}"]).split()
               if "amdgcn" in t]
    for target in targets:
        out = os.path.join(workdir, target.replace("/", "_") + ".elf")
        run([llvm_tool("clang-offload-bundler"), "--unbundle", "--type=o",
             f"--input={fat}", f"--targets={target}", f"--output={out}"])
        yield target.rsplit("-", 1)[-1], out


def kernels(elf):
    notes = run([llvm_tool("llvm-readelf"), "--notes", elf])
    result, current, in_kernels = [], None, False
    for line in notes.splitlines():
        if line.startswith("amdhsa.kernels:"):
            in_kernels = True
            continue
        if in_kernels and re.match(r"^amdhsa\.", line):
            in_kernels = False
        if not in_kernels:
            continue
        if line.startswith("  - "):
            if current:
                result.append(current)
            current = {}
        match = re.match(r"^ {4}\.([a-z_]+):\s+(\S+)", line)
        if current is not None and match:
            key, value = match.groups()
            if key == "name" or key in FIELDS:
                current[key] = value if key == "name" else int(value)
    if current:
        result.append(current)
    return result


def demangle(names):
    if not names:
        return {}
    for tool in (llvm_tool("llvm-cxxfilt"), "c++filt"):
        try:
            out = subprocess.run([tool], input="\n".join(names),
                                 capture_output=True, text=True,
                                 check=True).stdout
            return dict(zip(names, out.splitlines()))
        except (OSError, subprocess.CalledProcessError):
            continue
    return {name: name for name in names}


def short(name, width=78):
    return name if len(name) <= width else name[:width - 1] + "…"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("objects", nargs="+")
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--json", help="write every kernel to this file")
    parser.add_argument("--all", action="store_true",
                        help="print every kernel, not only the spilling ones")
    args = parser.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as workdir:
        for obj in args.objects:
            try:
                for arch, elf in code_objects(obj, workdir):
                    for kernel in kernels(elf):
                        kernel["arch"] = arch
                        kernel["object"] = os.path.relpath(obj, ROOT)
                        rows.append(kernel)
            except subprocess.CalledProcessError as error:
                print(f"error: cannot inspect {obj}: "
                      f"{(error.stderr or '').strip()}", file=sys.stderr)
                return 1
    names = demangle(sorted({row["name"] for row in rows}))
    for row in rows:
        row["pretty"] = names.get(row["name"], row["name"])

    def spills(row):
        return row.get("vgpr_spill_count", 0) or row.get("sgpr_spill_count", 0)

    spilling = [row for row in rows if spills(row)]
    scratch = [row for row in rows if not spills(row) and
               row.get("private_segment_fixed_size", 0)]
    arches = sorted({row["arch"] for row in rows})
    print(f"{len(rows)} kernels on {', '.join(arches) or 'no target'}: "
          f"{len(spilling)} spill, {len(scratch)} use scratch without "
          f"a spill count")
    header = f"{'VGPR':>5} {'vspill':>6} {'sspill':>6} {'scratch':>7} " \
             f"{'LDS':>6}  kernel"

    def line(row):
        return (f"{row.get('vgpr_count', 0):5d} "
                f"{row.get('vgpr_spill_count', 0):6d} "
                f"{row.get('sgpr_spill_count', 0):6d} "
                f"{row.get('private_segment_fixed_size', 0):7d} "
                f"{row.get('group_segment_fixed_size', 0):6d}  "
                f"{short(row['pretty'])} [{row['arch']}]")

    shown = rows if args.all else spilling + scratch
    if shown:
        print(header)
        for row in sorted(shown, key=lambda r: (r["arch"], -spills(r),
                                                 r["pretty"])):
            print(line(row))

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(rows, handle, indent=1)

    key = lambda row: f"{row['arch']}|{row['name']}"
    if args.write_baseline:
        baseline = {}
        if os.path.exists(args.baseline):
            with open(args.baseline) as handle:
                baseline = json.load(handle)
        for arch in arches:
            baseline[arch] = {
                row["name"]: {field: row.get(field, 0) for field in GROWTH}
                for row in spilling + scratch if row["arch"] == arch}
        with open(args.baseline, "w") as handle:
            json.dump(baseline, handle, indent=1, sort_keys=True)
            handle.write("\n")
        print(f"wrote {os.path.relpath(args.baseline, ROOT)} for "
              f"{', '.join(arches)}")
        return 0

    if not args.strict:
        return 0
    if not os.path.exists(args.baseline):
        print(f"error: --strict needs {args.baseline}", file=sys.stderr)
        return 1
    with open(args.baseline) as handle:
        baseline = json.load(handle)
    failures = []
    for row in spilling + scratch:
        accepted = baseline.get(row["arch"], {}).get(row["name"])
        if accepted is None:
            failures.append(f"new: {line(row)}")
            continue
        grown = [field for field in GROWTH
                 if row.get(field, 0) > accepted.get(field, 0)]
        if grown:
            failures.append(f"grew ({', '.join(grown)}): {line(row)}")
    missing = [arch for arch in arches if arch not in baseline]
    for arch in missing:
        print(f"note: no baseline for {arch}; every spilling kernel counts "
              f"as new (run --write-baseline on a known-good build)")
    if failures:
        print(f"FAIL: {len(failures)} kernel(s) outside the baseline")
        for failure in failures:
            print("  " + failure)
        return 1
    print("ok: no spill or scratch beyond the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
