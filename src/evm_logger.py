from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DEFAULT_CONTRACT_ABI

try:
    from web3 import Web3

    HAS_WEB3 = True
except Exception:
    HAS_WEB3 = False


SCALE_FACTOR = 1000


def _to_uint_scaled(val: float) -> int:
    return max(0, int(round(float(val) * SCALE_FACTOR)))


@dataclass(frozen=True)
class EvmConfig:
    enabled: bool = False
    rpc_url: str = "http://127.0.0.1:7545"
    contract_address: str = ""
    private_key: str = ""
    chain_id: int | None = None
    abi_path: Path = DEFAULT_CONTRACT_ABI
    max_tx: int = 20

    @classmethod
    def from_env(cls) -> EvmConfig:
        enabled = os.getenv("VERISTOCK_EVM_ENABLED", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        cid_raw = os.getenv("VERISTOCK_CHAIN_ID", "").strip()
        cid = int(cid_raw) if cid_raw.isdigit() else None
        return cls(
            enabled=enabled,
            rpc_url=os.getenv("VERISTOCK_RPC_URL", "http://127.0.0.1:7545").strip(),
            contract_address=os.getenv("VERISTOCK_CONTRACT_ADDRESS", "").strip(),
            private_key=os.getenv("VERISTOCK_PRIVATE_KEY", "").strip(),
            chain_id=cid,
            abi_path=Path(os.getenv("VERISTOCK_ABI_FILE", str(DEFAULT_CONTRACT_ABI))),
            max_tx=int(os.getenv("VERISTOCK_MAX_TX", "20")),
        )


def sync_decisions_to_evm(
    decisions: pd.DataFrame, cfg: EvmConfig
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally submit restock decisions to the DecisionLogger Solidity smart contract.

    Gracefully returns disabled/skipped status when EVM RPC is not configured.
    """
    if not cfg.enabled:
        return [], {"status": "disabled", "message": "EVM sync disabled (local hash-chain active)."}

    if not HAS_WEB3:
        return [], {"status": "unavailable", "message": "web3 package not installed."}

    if not cfg.contract_address or not cfg.private_key or not cfg.abi_path.exists():
        return [], {
            "status": "misconfigured",
            "message": "Set VERISTOCK_CONTRACT_ADDRESS, VERISTOCK_PRIVATE_KEY, and valid ABI file.",
        }

    w3 = Web3(Web3.HTTPProvider(cfg.rpc_url))
    if not w3.is_connected():
        return [], {"status": "unreachable", "message": f"Cannot connect to RPC {cfg.rpc_url}."}

    abi = json.loads(cfg.abi_path.read_text(encoding="utf-8"))
    account = w3.eth.account.from_key(cfg.private_key)
    contract = w3.eth.contract(
        address=Web3.to_checksum_address(cfg.contract_address), abi=abi
    )

    subset = decisions[decisions["need_restock"]].head(cfg.max_tx)
    nonce = w3.eth.get_transaction_count(account.address)
    gas_price = w3.eth.gas_price
    chain_id = cfg.chain_id or w3.eth.chain_id

    receipts: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for _, row in subset.iterrows():
        data_hash_bytes = bytes.fromhex(str(row["data_hash"])[:64])
        tx = contract.functions.recordDecision(
            str(row["prediction_id"]),
            str(row["ingredient"]),
            _to_uint_scaled(row["required_qty_horizon"]),
            _to_uint_scaled(row["available_stock"]),
            _to_uint_scaled(row["safety_stock"]),
            _to_uint_scaled(row["reorder_point"]),
            _to_uint_scaled(row["order_qty"]),
            max(0, int(round(float(row["lead_time_days"])))),
            max(0, int(round(float(row["shelf_life_days"])))),
            _to_uint_scaled(row["moq_units"]),
            str(row["decision_status"]),
            str(row["model"]),
            data_hash_bytes,
        ).build_transaction(
            {
                "from": account.address,
                "nonce": nonce,
                "gas": 350000,
                "gasPrice": gas_price,
                "chainId": chain_id,
            }
        )
        signed = w3.eth.account.sign_transaction(tx, cfg.private_key)
        tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        rcpt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
        receipts.append(
            {
                "ingredient": str(row["ingredient"]),
                "prediction_id": str(row["prediction_id"]),
                "tx_hash": tx_hash.hex(),
                "block_number": int(rcpt.blockNumber),
                "gas_used": int(rcpt.gasUsed),
                "status": "success" if int(rcpt.status) == 1 else "failed",
            }
        )
        nonce += 1

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    avg_gas = float(sum(r["gas_used"] for r in receipts) / max(1, len(receipts)))
    return receipts, {
        "status": "synced",
        "tx_count": len(receipts),
        "avg_gas_used": round(avg_gas, 1),
        "avg_tx_latency_ms": round(1000.0 * elapsed_s / max(1, len(receipts)), 2),
        "throughput_tps": round(len(receipts) / elapsed_s, 2),
    }
