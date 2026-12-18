from __future__ import annotations

import copy
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_merkle_root(hashes: list[str]) -> str:
    """Compute canonical SHA-256 Merkle root over a list of block hashes."""
    if not hashes:
        return hashlib.sha256(b"EMPTY").hexdigest()
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level = []
        for i in range(0, len(level), 2):
            combined = (level[i] + level[i + 1]).encode("utf-8")
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
    return level[0]


def _serialize_payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (bool, np.bool_)):
            payload[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            payload[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            payload[k] = round(float(v), 6) if not np.isnan(v) else 0.0
        else:
            payload[k] = str(v)
    return payload


def build_decision_ledger(
    decisions: pd.DataFrame,
    *,
    run_id: str,
    dataset_sha256: str,
    include_no_restock: bool = True,
    onchain_lookup: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Build a tamper-evident SHA-256 hash-chain ledger from decision records and measure latency."""
    t0 = time.perf_counter()
    onchain_lookup = onchain_lookup or {}
    subset = decisions if include_no_restock else decisions[decisions["need_restock"]]

    blocks: list[dict[str, Any]] = []
    prev_hash = "GENESIS"

    for _, row in subset.iterrows():
        payload = _serialize_payload(row)
        ing_key = str(payload.get("ingredient", ""))
        tx_meta = onchain_lookup.get(ing_key, {})
        payload["onchain_tx_hash"] = str(tx_meta.get("tx_hash", "OFFCHAIN_HASH_CHAIN"))
        payload["onchain_block_number"] = int(tx_meta.get("block_number", 0) or 0)

        timestamp = datetime.now(timezone.utc).isoformat()
        material = {
            "index": len(blocks),
            "timestamp_utc": timestamp,
            "run_id": run_id,
            "dataset_sha256": dataset_sha256,
            "previous_hash": prev_hash,
            "payload": payload,
        }
        block_hash = hashlib.sha256(
            json.dumps(material, sort_keys=True).encode("utf-8")
        ).hexdigest()

        blocks.append(
            {
                "index": len(blocks),
                "timestamp_utc": timestamp,
                "run_id": run_id,
                "dataset_sha256": dataset_sha256,
                "previous_hash": prev_hash,
                "hash": block_hash,
                "payload": payload,
            }
        )
        prev_hash = block_hash

    build_ms = (time.perf_counter() - t0) * 1000.0
    merkle_root = compute_merkle_root([b["hash"] for b in blocks])
    ledger_doc = {
        "schema_version": "2.0",
        "run_id": run_id,
        "dataset_sha256": dataset_sha256,
        "merkle_root": merkle_root,
        "block_count": len(blocks),
        "blocks": blocks,
    }

    t1 = time.perf_counter()
    verify_result = verify_ledger_data(ledger_doc)
    verify_ms = (time.perf_counter() - t1) * 1000.0

    n_blocks = max(1, len(blocks))
    perf = {
        "blocks_written": len(blocks),
        "ledger_build_ms": round(build_ms, 3),
        "avg_ms_per_block": round(build_ms / n_blocks, 4),
        "local_throughput_tps": round(n_blocks / max(build_ms / 1000.0, 1e-6), 1),
        "ledger_verify_ms": round(verify_ms, 3),
        "verified": bool(verify_result["valid"]),
    }
    return ledger_doc, perf


def verify_ledger_data(ledger_doc: dict[str, Any]) -> dict[str, Any]:
    """Recompute every block hash, chain link, and Merkle root to detect any tampering."""
    try:
        blocks = ledger_doc.get("blocks", [])
        if not isinstance(blocks, list) or not blocks:
            return {
                "valid": False,
                "block_count": 0,
                "broken_index": None,
                "reason": "Ledger contains no blocks.",
            }

        previous = "GENESIS"
        hashes: list[str] = []
        for idx, blk in enumerate(blocks):
            material = {
                "index": blk["index"],
                "timestamp_utc": blk["timestamp_utc"],
                "run_id": blk["run_id"],
                "dataset_sha256": blk["dataset_sha256"],
                "previous_hash": blk["previous_hash"],
                "payload": blk["payload"],
            }
            expected_hash = hashlib.sha256(
                json.dumps(material, sort_keys=True).encode("utf-8")
            ).hexdigest()

            if blk.get("index") != idx:
                return {
                    "valid": False,
                    "block_count": len(blocks),
                    "broken_index": idx,
                    "reason": f"Index mismatch at block {idx}.",
                }
            if blk.get("previous_hash") != previous:
                return {
                    "valid": False,
                    "block_count": len(blocks),
                    "broken_index": idx,
                    "reason": f"Broken previous_hash link at block {idx}.",
                }
            if blk.get("hash") != expected_hash:
                return {
                    "valid": False,
                    "block_count": len(blocks),
                    "broken_index": idx,
                    "reason": f"Payload hash mismatch at block {idx} (data tampered).",
                }
            previous = blk["hash"]
            hashes.append(blk["hash"])

        expected_merkle = compute_merkle_root(hashes)
        if ledger_doc.get("merkle_root") != expected_merkle:
            return {
                "valid": False,
                "block_count": len(blocks),
                "broken_index": len(blocks) - 1,
                "reason": "Merkle root mismatch.",
            }

        return {
            "valid": True,
            "block_count": len(blocks),
            "broken_index": None,
            "reason": "All block hashes, chain links, and Merkle root verified.",
        }
    except Exception as exc:
        return {
            "valid": False,
            "block_count": 0,
            "broken_index": None,
            "reason": f"Corrupted ledger structure: {exc}",
        }


def verify_ledger_file(path: Path) -> dict[str, Any]:
    """Safely load and verify a ledger JSON file without crashing on malformed JSON."""
    if not path.exists():
        return {
            "valid": False,
            "block_count": 0,
            "broken_index": None,
            "reason": "Ledger file not found.",
        }
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return verify_ledger_data(doc)
    except Exception as exc:
        return {
            "valid": False,
            "block_count": 0,
            "broken_index": None,
            "reason": f"Malformed JSON ledger: {exc}",
        }


def simulate_tamper(
    ledger_doc: dict[str, Any], block_index: int, field: str = "order_qty", delta: float = 500.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create an in-memory tampered copy of the ledger and run verification to prove detection."""
    tampered = copy.deepcopy(ledger_doc)
    blocks = tampered.get("blocks", [])
    if 0 <= block_index < len(blocks):
        current = blocks[block_index]["payload"].get(field, 0.0)
        if isinstance(current, (int, float)):
            blocks[block_index]["payload"][field] = round(float(current) + delta, 2)
        else:
            blocks[block_index]["payload"][field] = f"{current}_TAMPERED"
    check = verify_ledger_data(tampered)
    return tampered, check
