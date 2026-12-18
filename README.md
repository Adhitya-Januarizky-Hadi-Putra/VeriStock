# VeriStock

**Decision-Aware Blockchain Framework for Restaurant Food Supply Chain Management**

VeriStock is a reproducible research and decision-support platform that links **event-aware demand forecasting** (PyTorch Dual-Branch LSTM, HistGradientBoosting, SARIMA, Moving Average, and Seasonal Naive) with **perishability- and MOQ-constrained inventory replenishment** and **tamper-evident blockchain audit logging** (SHA-256 hash-chain + Merkle root + optional EVM Solidity smart contract).

---

## Key Capabilities

1. **Leakage-Free Data & BOM Pipeline (`src/data_pipeline.py`)**
   - Strict input schema & chronological coverage validation.
   - Balanced daily menu panel aggregation without future lookahead leakage.
   - Normalized Bill of Materials (BOM) ingredient extraction (merging plural/variant duplicates such as `egg`/`eggs`/`soft-boiled eggs`) with category-based shelf life, MOQ, and lead-time parameters.

2. **Fair Multi-Model Forecasting Benchmark (`src/forecasting.py`)**
   - 3-fold chronological rolling-origin evaluation across **5 models**:
     - `EventAwareLSTM` — 2-layer PyTorch LSTM (`hidden_size=64`, `dropout=0.2`, `lookback=28d`, menu embedding `dim=8`) fused with target-day contextual covariates (price ratio, promotion, special event, weather, cyclical calendar), trained with Adam (`lr=0.002`), chronological `80/20` train/validation split, and early stopping.
     - `EventAwareHGBR` — `HistGradientBoostingRegressor` with menu-isolated lags (1, 7, 14, 28), rolling means (7, 28), and permutation feature importance.
     - `SARIMA(1,0,1)(1,0,0,7)` — Statistical seasonal baseline fitted via conditional Gaussian MLE.
     - `MovingAverage28` and `SeasonalNaive7` — Classical operational baselines.
   - Consistent metrics across all folds: **MAE, RMSE, non-zero MAPE, sMAPE, and WAPE**.

3. **Constraint-Aware Inventory Decision Engine (`src/decision_engine.py`)**
   - Statistical safety stock accounting for both demand and lead-time variability:
     $$SS = z \cdot \sqrt{L \cdot \sigma_d^2 + \bar{d}^2 \cdot \sigma_L^2}, \quad ROP = (\bar{d} \cdot L) + SS$$
   - Real-world restaurant constraints:
     - **Ingredient perishability (shelf-life cap)** preventing spoilage over-ordering.
     - **Supplier Minimum Order Quantity (MOQ)** enforcement with split-delivery conflict flagging (`CAPPED_PERISHABLE`).
   - **FIFO Operational Replay** comparing Fill Rate (%), Stockout Units, Spoilage Food Waste Units, and Composite Cost across all 5 models from an identical model-independent initial stock.

4. **Tamper-Evident Cryptographic Ledger & EVM Smart Contract (`src/blockchain_ledger.py`, `src/evm_logger.py`, `contracts/DecisionLogger.sol`)**
   - Chained SHA-256 `DecisionRecord` blocks bound to `timestamp_utc`, `run_id`, `dataset_sha256`, `previous_hash`, and canonical `merkle_root`.
   - Built-in interactive **Tamper-Detection Simulator** and microsecond latency/throughput benchmarking.
   - Production-style Solidity `^0.8.20` smart contract (`contracts/DecisionLogger.sol`) with role-based access control (`onlyAuthorized`), duplicate hash protection, chained `previousRecordHash`, and indexed `DecisionRecorded` events.

---

## Project Structure

```text
VeriStock/
├── app.py                              # Interactive Streamlit dashboard (6 tabs)
├── contracts/
│   ├── DecisionLogger.sol              # Solidity ^0.8.20 smart contract (RBAC + events)
│   └── abi/DecisionLogger.abi.json     # Contract ABI
├── data/
│   └── restaurant_sales_data.csv       # Reproducible restaurant benchmark dataset (10,000 rows)
├── docs/
│   ├── Revised_Manuscript_Infortech.docx   # Revised journal manuscript addressing all reviewer comments
│   ├── Response_to_Reviewers.docx          # Point-by-point reviewer response matrix
│   └── SMART_CONTRACT_SPEC.md              # Smart contract schema, gas & platform specification
├── outputs/                            # Generated benchmark CSVs, ledger JSON, manifest & figures
├── scripts/
│   └── build_revised_journal.py        # Reproducible generator for journal figures & DOCX files
├── src/
│   ├── config.py                       # Typed hyperparameters & inventory policy dataclasses
│   ├── data_pipeline.py                # Validation, leakage-free panel & normalized BOM
│   ├── forecasting.py                  # LSTM, HGBR, SARIMA, MA-28, SNaive-7 benchmark
│   ├── decision_engine.py              # ROP, shelf-life cap, MOQ & FIFO waste replay
│   ├── blockchain_ledger.py            # SHA-256 hash-chain, Merkle root & tamper simulator
│   ├── evm_logger.py                   # Optional Web3 EVM smart contract synchronization
│   └── pipeline.py                     # End-to-end timed orchestrator CLI
├── tests/
│   └── test_veristock.py               # Automated pytest suite (unit + Streamlit AppTest)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── run_app.bat
```

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.11+ recommended)
python -m pip install -r requirements.txt

# 2. Run the full end-to-end benchmark and generate artifacts
python -m src.pipeline --horizon 30

# 3. Run automated verification tests
python -m pytest -v

# 4. Launch the interactive Streamlit dashboard
streamlit run app.py
```

On Windows, you can also double-click `run_app.bat`.

### Optional EVM Smart Contract Sync

Copy `.env.example` to `.env`, deploy `contracts/DecisionLogger.sol` to a local EVM node (Ganache / Hardhat / Anvil) or Sepolia testnet, and set:

```env
VERISTOCK_EVM_ENABLED=true
VERISTOCK_RPC_URL=http://127.0.0.1:7545
VERISTOCK_CONTRACT_ADDRESS=0x...
VERISTOCK_PRIVATE_KEY=0x...
```

---

## Author

**Adhitya Januarizky Hadi Putra** (NIM 14240045)  
Master's Program in Informatics / Information Technology
