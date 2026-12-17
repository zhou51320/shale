#!/usr/bin/env python3
"""End-to-end test the offline vocabulary helper with a tiny synthetic Qwen4 GGUF header."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path


def gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_fixture(path: Path, vocab_size: int = 132_000) -> set[int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "terminal" / "tools"))
    import strata_tokenizer as tokenizer

    tokens = [tokenizer.BYTE_TO_UNICODE[b] for b in range(256)]
    cjk = [chr(0x4E00 + i) for i in range(512)]
    tokens.extend("".join(tokenizer.BYTE_TO_UNICODE[b] for b in char.encode("utf-8")) for char in cjk)
    cjk_ids = set(range(256, 256 + len(cjk)))
    index = 0
    while len(tokens) < vocab_size:
        # Every character remains inside GPT-2's reversible byte alphabet.
        tokens.append("x" + format(index, "x"))
        index += 1
    token_array = struct.pack("<IQ", 8, len(tokens)) + b"".join(gguf_string(t) for t in tokens)
    merges_array = struct.pack("<IQ", 8, 0)
    types_array = struct.pack("<IQ", 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *([1] * len(tokens)))
    metadata = [
        ("tokenizer.ggml.model", 8, gguf_string("gpt2")),
        ("tokenizer.ggml.pre", 8, gguf_string("qwen4")),
        ("tokenizer.ggml.tokens", 9, token_array),
        ("tokenizer.ggml.merges", 9, merges_array),
        ("tokenizer.ggml.token_type", 9, types_array),
    ]
    with path.open("wb") as stream:
        stream.write(struct.pack("<IIQQ", 0x46554747, 3, 0, len(metadata)))
        for key, kind, payload in metadata:
            stream.write(gguf_string(key))
            stream.write(struct.pack("<I", kind))
            stream.write(payload)
    return cjk_ids


def main() -> int:
    bundle = Path(sys.argv[1]).resolve()
    python = bundle / "python/bin/python3.12"
    helper = bundle / "tools/prepare_qwen4_draft_vocab.sh"
    work = bundle / "model-data"
    work.mkdir(parents=True, exist_ok=True)
    model = work / "synthetic-qwen4.gguf"
    vocab = work / "synthetic-qwen4-draft.bin"
    cjk_ids = write_fixture(model)
    env = os.environ.copy()
    env["PYTHONHOME"] = str(bundle / "python")
    env["PYTHONPATH"] = ":".join(
        str(bundle / part) for part in ("python-packages", "terminal", "terminal/tools")
    )
    env["LD_LIBRARY_PATH"] = ":".join(str(bundle / part) for part in ("lib", "python/lib"))
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    subprocess.run([str(helper), str(model), str(vocab)], check=True, env=env, capture_output=True, text=True)
    if vocab.stat().st_size != 80_512 * 4:
        raise SystemExit(f"wrong draft vocab size: {vocab.stat().st_size}")
    ids = [item[0] for item in struct.iter_unpack("<i", vocab.read_bytes())]
    if len(set(ids)) != 80_512 or min(ids) < 0 or max(ids) >= 132_000:
        raise SystemExit("draft vocab does not contain 80,512 unique in-range IDs")
    if not cjk_ids.issubset(ids):
        raise SystemExit("the bilingual-balanced vocabulary did not retain all fixture Chinese tokens")
    if json.loads((work / "tokenizer/tokenizer.json").read_text())['pre'] != "qwen4":
        raise SystemExit("the extracted tokenizer pre-tokenizer did not match Qwen4")
    print("offline IQ3_S tokenizer extraction and wave-aligned 80,512 vocabulary: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
