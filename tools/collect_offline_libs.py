#!/usr/bin/env python3
"""Collect non-system ELF dependencies into a relocatable bundle library folder.

The NVIDIA driver API (libcuda.so.1) is intentionally supplied by the target
machine's installed driver and is the only unresolved dependency allowed.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DRIVER_LIBS = ("libcuda.so.1", "libnvidia-*.so*")
SYSTEM_PREFIXES = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")
LDD_DEP = re.compile(r"^\s*(\S+)\s+=>\s+(\S+)")
LDD_DIRECT = re.compile(r"^\s*(/\S+)\s+\(0x")


def is_driver(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in DRIVER_LIBS)


def soname(path: Path) -> str:
    done = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True)
    match = re.search(r"\(SONAME\).*\[([^\]]+)\]", done.stdout)
    return match.group(1) if match else path.name


def dependencies(path: Path, search: list[Path]) -> tuple[list[tuple[str, Path]], list[str]]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in search)
    done = subprocess.run(["ldd", str(path)], capture_output=True, text=True, env=env, check=True)
    found: list[tuple[str, Path]] = []
    missing: list[str] = []
    for line in done.stdout.splitlines():
        if "not found" in line:
            missing.append(line.split("=>", 1)[0].strip())
            continue
        match = LDD_DEP.match(line)
        if match:
            found.append((match.group(1), Path(match.group(2))))
            continue
        direct = LDD_DIRECT.match(line)
        if direct:
            found.append((Path(direct.group(1)).name, Path(direct.group(1))))
    return found, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", action="append", required=True, type=Path)
    parser.add_argument("--search", action="append", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--also", action="append", default=[], help="required dlopen library glob in --search")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    search = [args.out, *args.search]
    copied: dict[str, Path] = {}
    queue = list(args.binary)
    system: set[str] = set()

    for pattern in args.also:
        hits = sorted({p for folder in args.search for p in folder.glob(pattern) if p.is_file()})
        if not hits:
            parser.error(f"--also {pattern!r} matched no files in the search paths")
        for source in hits:
            name = soname(source.resolve())
            destination = args.out / name
            if name not in copied:
                shutil.copy2(source.resolve(), destination)
                copied[name] = source.resolve()
                queue.append(destination)

    seen: set[Path] = set()
    missing_all: set[str] = set()
    while queue:
        item = queue.pop().resolve()
        if item in seen:
            continue
        seen.add(item)
        found, missing = dependencies(item, search)
        missing_all.update(name for name in missing if not is_driver(name))
        for name, source in found:
            if is_driver(name):
                continue
            if any(str(source).startswith(prefix) for prefix in SYSTEM_PREFIXES):
                system.add(name)
                continue
            source = source.resolve()
            dest_name = soname(source)
            if dest_name in copied:
                continue
            destination = args.out / dest_name
            shutil.copy2(source, destination)
            copied[dest_name] = source
            queue.append(destination)

    if missing_all:
        print("unresolved non-driver ELF dependencies:", file=sys.stderr)
        for name in sorted(missing_all):
            print(f"  {name}", file=sys.stderr)
        return 1

    (args.out / "SYSTEM-LIBS.txt").write_text(
        "Ubuntu 24.04 system libraries used by this bundle:\n"
        + "".join(f"  {name}\n" for name in sorted(system))
        + "\nThe NVIDIA driver supplies libcuda.so.1; install driver 580.65 or newer for CUDA 13.0.\n",
        encoding="utf-8",
    )
    print(f"bundled {len(copied)} ELF libraries; checked {len(seen)} ELF files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
