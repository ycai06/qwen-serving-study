"""Reject corrupted window, bisection and flag archives without starting a server."""

import hashlib
import io
import json
import shutil
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import flip_bisect_report as bisect
import flip_flag as flag
import flip_windows_report as windows


def read_rows(folder):
    return [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]


class ArchiveTests(unittest.TestCase):
    def check_copy(self, module, rows):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "archive"
            shutil.copytree(module.ARCHIVE, folder)
            (folder / "rows.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            with (
                patch.object(module, "ARCHIVE", folder),
                redirect_stdout(io.StringIO()),
            ):
                if module is flag:
                    flag.check(folder)
                else:
                    module.load(folder)

    def test_config_and_fresh_builds(self):
        for module in (flag, windows, bisect):
            with (
                self.subTest(module=module.__name__),
                tempfile.TemporaryDirectory() as tmp,
                redirect_stdout(io.StringIO()),
            ):
                folder = Path(tmp) / "fresh"
                shutil.copytree(module.ARCHIVE, folder)
                check = module.check if module is flag else module.load
                path = folder / "config.json"
                config = json.loads(path.read_text())
                config["hashes"]["libggml-cuda.so"] = "0" * 64
                path.write_text(json.dumps(config))
                check(folder)
                if module is not flag:
                    with (
                        patch.object(module, "ARCHIVE", folder),
                        self.assertRaisesRegex(ValueError, "build mismatch"),
                    ):
                        check(folder)
                config["hashes"]["libggml-cuda.so"] = "bad"
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "binary digest"):
                    check(folder)
                config["experiment"] = "other"
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "experiment"):
                    check(folder)

    def test_mismatched_digit_ids(self):
        for module, index in [(flag, 1), (windows, 0)]:
            with (
                self.subTest(module=module.__name__),
                self.assertRaisesRegex(ValueError, "Digit token mismatch"),
            ):
                rows = read_rows(module.ARCHIVE)
                rows[index]["top"][0]["id"] = 99
                self.check_copy(module, rows)

    def test_window_schedule(self):
        rows = read_rows(windows.ARCHIVE)
        self.check_copy(windows, rows)
        for bad in (rows[:-1], rows + [rows[-1]], [rows[1], rows[0], *rows[2:]]):
            with self.subTest(count=len(bad)), self.assertRaises(ValueError):
                self.check_copy(windows, bad)

    def test_window_controls(self):
        rows = read_rows(windows.ARCHIVE)
        for i, key, value in [
            (0, "tensor", "l_last-0"),
            (0, "mask", 31),
            (0, "sha256", "0" * 64),
            (96, "batches", [13, 852, 512, 4]),
            (0, "restored", [865]),
            (0, "created", [13]),
            (0, "raw", []),
            (0, "raw", [float("nan"), 0.0]),
            (0, "raw", [1.0, 1.0]),
            (0, "finish", "stop"),
            (0, "batches", [13, 852, 512, 4, 1]),
            (0, "top", []),
            (0, "answer", "9"),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                bad = rows.copy()
                bad[i] = {**rows[i], key: value}
                self.check_copy(windows, bad)

    def test_flag_controls(self):
        rows = read_rows(flag.ARCHIVE)
        self.check_copy(flag, rows)
        with self.assertRaises(ValueError):
            self.check_copy(flag, rows[:-2])
        for i, key, value in [
            (0, "scores", True),
            (0, "setting", "0"),
            (0, "sha256", "0" * 64),
            (1, "cache_n", 1),
            (1, "restored", [865]),
            (1, "prompt_n", 1380),
            (1, "finish", "bad"),
            (0, "finish", "length"),
            (1, "created", []),
            (0, "top", rows[1]["top"]),
            (1, "top", []),
            (1, "seconds", float("inf")),
            (4, "answer", "59"),
            (5, "answer", "59"),
            (11, "answer", "100"),
        ]:
            with self.subTest(index=i, field=key), self.assertRaises(ValueError):
                bad = rows.copy()
                bad[i] = {**rows[i], key: value}
                self.check_copy(flag, bad)


class BisectTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_rows(bisect.ARCHIVE)
        self.edge = json.loads((bisect.ARCHIVE / "edge.json").read_text())

    def test_incomplete_or_extra_search(self):
        bisect.validate(self.rows, self.edge)
        for rows in (
            self.rows[:-1],
            self.rows + [self.rows[-1]],
            self.rows[:4] + self.rows[5:],
        ):
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                bisect.validate(rows, self.edge)

    def test_trial_tampering(self):
        for i, key, value in [
            (4, "end", 1),
            (-2, "start", 0),
            (-2, "tensor", self.rows[0]["tensor"]),
            (-6, "tensor", "0" * 64),
            (0, "raw", [0.0, 0.0]),
            (0, "finish", "stop"),
            (0, "batches", [13, 852, 448, 64, 4]),
        ]:
            with self.subTest(index=i, field=key), self.assertRaises(ValueError):
                bad = self.rows.copy()
                bad[i] = {**self.rows[i], key: value}
                bisect.validate(bad, self.edge)

    def test_wrong_digit_token_id(self):
        self.rows[0]["top"][0]["id"] = 15
        with self.assertRaises(ValueError):
            bisect.validate(self.rows, self.edge)

    def test_changed_confirmation(self):
        for field in ("answer", "top", "raw"):
            self.rows[-6][field] = self.rows[0][field]
        with self.assertRaisesRegex(ValueError, "repeat"):
            bisect.validate(self.rows, self.edge)

    def test_edge_metadata(self):
        for key, value in [
            ("index", 0),
            ("channel", 8),
            ("token", 14),
            ("before", self.edge["after"]),
            ("after", 0.1),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                bisect.validate(self.rows, {**self.edge, key: value})

    def test_capture_only_reconstruction(self):
        baseline = struct.pack("<3f", 1, 2, 3)
        donor = struct.pack("<3f", 4, 5, 6)
        swapped = struct.pack("<3f", 1, 5, 3)
        rows = [{"start": 1, "end": 2, "tensor": hashlib.sha256(swapped).hexdigest()}]
        edge = {"index": 1, "before": 2, "after": 5}
        with tempfile.TemporaryDirectory() as tmp, patch.object(bisect, "SIZE", 3):
            root = Path(tmp)
            for mode, buf in [("baseline", baseline), ("one-tile", donor)]:
                folder = root / f"stock-{mode}-1"
                folder.mkdir()
                (folder / (bisect.NAME + ".bin")).write_bytes(buf)
            bisect.verify_capture(root, rows, edge)
            with self.assertRaisesRegex(ValueError, "Edge differs"):
                bisect.verify_capture(root, rows, {**edge, "after": 4})
            rows[0]["tensor"] = hashlib.sha256(donor).hexdigest()
            with self.assertRaisesRegex(ValueError, "Replacement differs"):
                bisect.verify_capture(root, rows, edge)
