#!/usr/bin/env python3
"""Validate the structure and anonymity of the released source package."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMPLEMENTATIONS = (
    ROOT / "implementations" / "ddpm_imagenet256",
    ROOT / "implementations" / "sd35_medium_ffhq768",
)
TASKS = {
    "linear": (
        "box_inpainting",
        "random_inpainting",
        "super_resolution",
        "compressed_sensing",
        "gaussian_deblur",
        "motion_deblur",
    ),
    "nonlinear": (
        "nonlinear_deblur",
        "jpeg",
        "hdr",
        "colorization",
    ),
}
REQUIRED_TOP_LEVEL = (
    "implementations",
    "operators",
    "datasets",
    "environments",
    "metrics",
    "docs",
)
REQUIRED_TOP_LEVEL_FILES = (
    "README.md",
    "requirements.txt",
    "environment.yml",
)
EXCLUDED_SUFFIXES = {
    ".ckpt",
    ".jpeg",
    ".jpg",
    ".npy",
    ".npz",
    ".png",
    ".pth",
    ".pt",
    ".safetensors",
}
TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".txt",
    ".yaml",
    ".yml",
}
SENSITIVE_PATTERNS = {
    "Windows user path": re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    "Unix root path": re.compile(r"(?<![\w.])/" + "root" + r"/"),
    "private IPv4 address": re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    ),
    "email address": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE,
    ),
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY"),
}
OPERATOR_LOCKS = {
    ROOT / "operators" / "ddpm_imagenet256": {
        "packaged_anonymized_shared_operator_sha256": "dps_fixed_operators.py",
        "packaged_anonymized_extra_task_generator_sha256":
            "extend_dps_fixed_degradations_v2_extra_tasks.py",
    },
    ROOT / "operators" / "sd35_medium_ffhq768": {
        "packaged_anonymized_shared_operator_sha256": "fixed_sd35_operators.py",
        "packaged_anonymized_generator_sha256":
            "generate_degraded_sd35_768.py",
    },
}
METRIC_LOCKS = (
    (
        ROOT / "metrics" / "ddpm_imagenet256" / "PROTOCOL_LOCK.json",
        "evaluate_ddpm.py",
    ),
    (
        ROOT / "metrics" / "sd35_ffhq768" / "PROTOCOL_LOCK.json",
        "evaluate_sd35.py",
    ),
)


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def verify_layout(errors: list[str]) -> None:
    for name in REQUIRED_TOP_LEVEL:
        if not (ROOT / name).is_dir():
            fail(errors, f"missing top-level directory: {name}")
    for name in REQUIRED_TOP_LEVEL_FILES:
        path = ROOT / name
        if not path.is_file() or not path.read_text(encoding="utf-8-sig").strip():
            fail(errors, f"missing or empty top-level file: {name}")

    for implementation in IMPLEMENTATIONS:
        if not implementation.is_dir():
            fail(errors, f"missing implementation: {implementation.relative_to(ROOT)}")
            continue
        for category, tasks in TASKS.items():
            actual_root = implementation / category
            actual = {
                path.name for path in actual_root.iterdir() if path.is_dir()
            } if actual_root.is_dir() else set()
            expected = set(tasks)
            if actual != expected:
                fail(
                    errors,
                    f"{implementation.name}/{category}: "
                    f"expected {sorted(expected)}, got {sorted(actual)}",
                )
            for task in tasks:
                code_root = actual_root / task / "code"
                if not code_root.is_dir():
                    fail(errors, f"missing task code directory: {code_root}")
                    continue
                for required in ("README.md", "FROZEN_CONFIG.json", "RUN_FULL.sh"):
                    if not (code_root / required).is_file():
                        fail(errors, f"missing {required}: {code_root}")


def verify_sources(errors: list[str]) -> tuple[int, int]:
    python_count = 0
    json_count = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            fail(errors, f"cache file included: {path.relative_to(ROOT)}")
        if path.suffix.lower() in EXCLUDED_SUFFIXES:
            fail(errors, f"binary asset included: {path.relative_to(ROOT)}")

        if path.suffix == ".py":
            python_count += 1
            try:
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            except Exception as exc:
                fail(errors, f"Python parse failure in {path.relative_to(ROOT)}: {exc}")
        elif path.suffix == ".json":
            json_count += 1
            try:
                json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                fail(errors, f"JSON parse failure in {path.relative_to(ROOT)}: {exc}")

        if path.suffix.lower() in TEXT_SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                fail(errors, f"non-UTF-8 text file: {path.relative_to(ROOT)}")
                continue
            for label, pattern in SENSITIVE_PATTERNS.items():
                if pattern.search(text):
                    fail(errors, f"{label} in {path.relative_to(ROOT)}")
    return python_count, json_count


def verify_manifest(errors: list[str]) -> int:
    manifest_path = ROOT / "MANIFEST_SHA256.txt"
    if not manifest_path.is_file():
        fail(errors, "missing MANIFEST_SHA256.txt")
        return 0

    records = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        records[relative] = digest

    expected_files = [
        path for path in ROOT.rglob("*")
        if path.is_file() and path != manifest_path
    ]
    expected_names = {path.relative_to(ROOT).as_posix() for path in expected_files}
    if set(records) != expected_names:
        fail(errors, "SHA-256 manifest file list does not match the package")
        return len(records)

    for path in expected_files:
        relative = path.relative_to(ROOT).as_posix()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if records[relative] != actual:
            fail(errors, f"SHA-256 mismatch: {relative}")
    return len(records)


def verify_operator_locks(errors: list[str]) -> None:
    for root, fields in OPERATOR_LOCKS.items():
        lock_path = root / "SOURCE_LOCK.json"
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            fail(errors, f"cannot read operator source lock {lock_path}: {exc}")
            continue
        for field, relative in fields.items():
            path = root / relative
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if lock.get(field) != actual:
                fail(errors, f"operator source-lock mismatch: {path.relative_to(ROOT)}")

        manifest_path = root / "COPY_MANIFEST_SHA256.txt"
        records = {}
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, relative = line.split("  ", 1)
                records[relative] = digest
        expected = [
            path for path in root.rglob("*")
            if path.is_file() and path != manifest_path
        ]
        names = {path.relative_to(root).as_posix() for path in expected}
        if set(records) != names:
            fail(errors, f"operator manifest file list mismatch: {root.relative_to(ROOT)}")
            continue
        for path in expected:
            relative = path.relative_to(root).as_posix()
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if records[relative] != actual:
                fail(errors, f"operator manifest mismatch: {path.relative_to(ROOT)}")


def verify_metric_lock(errors: list[str]) -> None:
    for lock_path, evaluator_name in METRIC_LOCKS:
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
            records = lock["packaged_four_metric_sha256"]
        except Exception as exc:
            fail(errors, f"cannot read metric protocol lock {lock_path}: {exc}")
            continue
        metric_root = lock_path.parent
        for relative, expected in records.items():
            path = metric_root / relative
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                fail(
                    errors,
                    f"metric protocol-lock mismatch: {path.relative_to(ROOT)}",
                )
        evaluator = (metric_root / evaluator_name).read_text(encoding="utf-8-sig")
        if "isc=True" in evaluator or "kid=True" in evaluator:
            fail(
                errors,
                f"disabled distribution metric is enabled in {evaluator_name}",
            )


def main() -> int:
    errors: list[str] = []
    verify_layout(errors)
    python_count, json_count = verify_sources(errors)
    verify_operator_locks(errors)
    verify_metric_lock(errors)
    manifest_count = verify_manifest(errors)

    if errors:
        print("RELEASE CHECK FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("RELEASE CHECK PASSED")
    print(f"- implementations: {len(IMPLEMENTATIONS)}")
    print(f"- tasks per implementation: {sum(map(len, TASKS.values()))}")
    print(f"- Python files parsed: {python_count}")
    print(f"- JSON files parsed: {json_count}")
    print(f"- files covered by SHA-256 manifest: {manifest_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
