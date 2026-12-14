#!/usr/bin/env python3
"""Behavior tests for the offline Qwen4 server config writer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
WRITER = REPO / "tools" / "configure_qwen4_server.py"
PRESET = REPO / "presets" / "rtx2080ti-22gb-mod.json"
MODEL_NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"


class ServerConfigModes(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "bundle"
        (self.root / "engine").mkdir(parents=True)
        (self.root / "model-data" / "tokenizer").mkdir(parents=True)
        (self.root / "presets").mkdir()
        shutil.copy2(PRESET, self.root / "presets" / PRESET.name)
        (self.root / "engine" / "strata-poly").write_bytes(b"engine-fixture")
        self.reader = self.root / "engine" / "strata-vision"
        self.reader.write_bytes(b"vision-helper-fixture")
        self.model = Path(self.temp.name) / "models" / MODEL_NAME
        self.model.parent.mkdir()
        self.model.write_bytes(b"model-fixture")
        self.vocab = self.root / "model-data" / "draft.bin"
        self.vocab.write_bytes(b"draft-fixture")
        (self.root / "model-data" / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        self.mmproj = Path(self.temp.name) / "mmproj-BF16.gguf"
        self.mmproj.write_bytes(b"mmproj-fixture")
        self.config = self.root / "model-data" / "serve-config.json"

    def write_config(self, mode, *, mmproj=None):
        args = [
            sys.executable, str(WRITER), "--bundle-root", str(self.root),
            "--model", str(self.model), "--vocab", str(self.vocab),
            "--tokenizer", str(self.root / "model-data" / "tokenizer"),
            "--vision-mode", mode, "--host", "127.0.0.1", "--port", "8080",
        ]
        if mmproj is not None:
            args += ["--mmproj", str(mmproj)]
        return subprocess.run(args, capture_output=True, text=True, check=False)

    def test_off_mode_needs_no_mmproj_and_omits_vision(self):
        result = self.write_config("off")
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertNotIn("vision", config)
        self.assertEqual(config["model"], str(self.model.resolve()))
        self.assertEqual(config["log"], str((self.root / "model-data" / "shale-engine.log").resolve()))
        args = config["args"]
        self.assertEqual(args[:2], ["--model", str(self.model.resolve())])
        self.assertEqual(args[args.index("--draft-vocab-file") + 1], str(self.vocab.resolve()))
        self.assertNotIn("--draft-model", args)

    def test_cpu_mode_configures_local_mmproj_without_gpu(self):
        result = self.write_config("cpu", mmproj=self.mmproj)
        self.assertEqual(result.returncode, 0, result.stderr)
        vision = json.loads(self.config.read_text(encoding="utf-8"))["vision"]
        self.assertEqual(vision["exe"], str(self.reader.resolve()))
        self.assertEqual(vision["mmproj"], str(self.mmproj.resolve()))
        self.assertEqual(vision["model"], str(self.model.resolve()))
        self.assertIs(vision["gpu"], False)
        self.assertEqual(vision["max_tokens"], 300)

    def test_gpu_mode_configures_local_mmproj_and_gpu_reader(self):
        result = self.write_config("gpu", mmproj=self.mmproj)
        self.assertEqual(result.returncode, 0, result.stderr)
        vision = json.loads(self.config.read_text(encoding="utf-8"))["vision"]
        self.assertEqual(vision["exe"], str(self.reader.resolve()))
        self.assertEqual(vision["mmproj"], str(self.mmproj.resolve()))
        self.assertIs(vision["gpu"], True)
        self.assertEqual(vision["max_tokens"], 1024)

    def test_enabled_vision_requires_existing_mmproj_and_does_not_write(self):
        missing = Path(self.temp.name) / "absent-mmproj.gguf"
        result = self.write_config("gpu", mmproj=missing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mmproj", result.stderr.lower())
        self.assertFalse(self.config.exists())

    def test_enabled_vision_requires_reader_and_does_not_write(self):
        self.reader.unlink()
        result = self.write_config("cpu", mmproj=self.mmproj)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("strata-vision", result.stderr)
        self.assertFalse(self.config.exists())

    def test_invalid_mode_is_rejected_without_config(self):
        result = self.write_config("cuda", mmproj=self.mmproj)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("off, cpu, gpu", result.stderr)
        self.assertFalse(self.config.exists())


if __name__ == "__main__":
    unittest.main()
