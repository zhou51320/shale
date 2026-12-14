#!/usr/bin/env python3
"""Write the relocatable Qwen4 API config for the offline sm_75 bundle."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


PRESET_NAME = "rtx2080ti-22gb-mod.json"
CONFIG_NAME = "serve-config.json"
VISION_TOKENS = {"cpu": 300, "gpu": 1024}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--vision-mode", default="off", help="off, cpu, or gpu (default: off)")
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    if args.vision_mode not in ("off", "cpu", "gpu"):
        parser.error(f"--vision-mode must be one of: off, cpu, gpu; got {args.vision_mode!r}")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def require_file(path: Path, description: str) -> Path:
    absolute = path.expanduser().resolve()
    if not absolute.is_file():
        raise ValueError(f"{description} file not found: {absolute}")
    return absolute


def make_config(args: argparse.Namespace) -> tuple[Path, dict]:
    root = args.bundle_root.expanduser().resolve()
    engine = root / "engine" / "strata-poly"
    if not engine.is_file():
        raise ValueError(f"Shale engine not found: {engine}")
    model = require_file(args.model, "model shard")
    vocab = require_file(args.vocab, "draft vocabulary")
    tokenizer_dir = args.tokenizer.expanduser().resolve()
    if not (tokenizer_dir / "vocab.json").is_file():
        raise ValueError(f"tokenizer vocab.json not found: {tokenizer_dir / 'vocab.json'}")
    preset_path = root / "presets" / PRESET_NAME
    if not preset_path.is_file():
        raise ValueError(f"2080 Ti preset not found: {preset_path}")
    try:
        config = json.loads(preset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read preset {preset_path}: {exc}") from exc

    config.pop("_comment", None)
    config["exe"] = str(engine)
    config["model"] = str(model)
    config["tokenizer"] = str(tokenizer_dir)
    config["host"] = args.host
    config["port"] = args.port
    config["log"] = str((root / "model-data" / "shale-engine.log").resolve())
    config.setdefault("env", {})["STRATA_GDN_MMA"] = "1"

    clean_args: list[str] = []
    i = 0
    preset_args = config.get("args", [])
    while i < len(preset_args):
        if preset_args[i] in ("--draft-model", "--model"):
            if preset_args[i] == "--model":
                clean_args.extend(("--model", str(model)))
            i += 2
            continue
        if preset_args[i] == "--draft-vocab-file":
            clean_args.extend((preset_args[i], str(vocab)))
            i += 2
            continue
        clean_args.append(preset_args[i])
        i += 1
    if "--model" not in clean_args:
        clean_args[0:0] = ["--model", str(model)]
    config["args"] = clean_args
    config.pop("vision", None)

    if args.vision_mode != "off":
        reader = root / "engine" / "strata-vision"
        if not reader.is_file():
            raise ValueError(f"vision reader not found: {reader}; use the vision-enabled offline bundle")
        if args.mmproj is None:
            raise ValueError("--mmproj is required when --vision-mode is cpu or gpu")
        mmproj = require_file(args.mmproj, "Qwen4 mmproj")
        use_gpu = args.vision_mode == "gpu"
        config["vision"] = {
            "exe": str(reader),
            "mmproj": str(mmproj),
            "model": str(model),
            "gpu": use_gpu,
            "max_tokens": VISION_TOKENS[args.vision_mode],
        }
        if not use_gpu:
            config["vision"]["threads"] = max(1, (os.cpu_count() or 8) // 2)

    return root / "model-data" / CONFIG_NAME, config


def write_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=".serve-config.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        path, config = make_config(args)
        write_config(path, config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Server config written: {path}")
    print(f"Vision mode: {args.vision_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
