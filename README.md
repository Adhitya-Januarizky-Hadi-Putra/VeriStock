<p align="center">
  <img src="assets/veristock_logo.png" alt="VeriStock Logo" width="180"/>
</p>

<h1 align="center">VeriStock</h1>
<p align="center">
  <strong>Decision-Aware Blockchain Framework for Restaurant Food Supply Chain Management</strong><br/>
  Event-Aware LSTM &amp; Gradient Boosting Demand Forecasting · Perishability &amp; MOQ Decision Engine · Tamper-Evident Audit Ledger &amp; Solidity Smart Contract
</p>

<p align="center">
  <a href="https://github.com/Adhitya-Januarizky-Hadi-Putra/VeriStock/actions/workflows/ci.yml">
    <img src="https://github.com/Adhitya-Januarizky-Hadi-Putra/VeriStock/actions/workflows/ci.yml/badge.svg" alt="CI Status"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Solidity-%5E0.8.20-363636?logo=solidity&logoColor=white" alt="Solidity ^0.8.20"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Tests-7%20Passed-0f766e" alt="Tests"/>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2dd4bf" alt="MIT License"/>
  </a>
</p>

---

## Overview & Research Motivation

Restaurant food supply chains suffer from simultaneous **stockouts** and **perishable food spoilage**. According to the **UNEP Food Waste Index Report (2024)**, the food service sector accounts for **290 million tonnes (28%)** of global consumer-level food waste annually. Existing restaurant inventory tools rely on static averages, while most agri-food blockchain systems act merely as passive post-hoc traceability ledgers.

**VeriStock** bridges this research gap through a **Design Science Research (DSR)** artifact that transforms blockchain from a passive log into a **decision-aware audit layer** tightly coupled with event-aware demand forecasting and constraint-aware inventory replenishment.

<p align="center">
  <img src="outputs/figures/fig1_dsr_architecture.png" alt="VeriStock DSR and 4-Layer Architecture" width="90%"/>
</p>

---

## Research-to-Code Traceability

Every section of the accompanying journal manuscript maps directly to reproducible code in this repository:

| Manuscript Section | Research Contribution | Executable Module |
| :--- | :--- | :--- |
| **Sec. 3.2** | Leakage-free POS preprocessing, daily panel & normalized BOM (56 ingredients) | [`src/data_pipeline.py`](src/data_pipeline.py) |
| **Sec. 3.3** | Fair 3-fold rolling benchmark: Dual-Branch Event-Aware LSTM, HGBR, SARIMA, MA-28, SNaive-7 | [`src/forecasting.py`](src/forecasting.py) |
| **Sec. 3.4** | Lead-time-variable ROP/SS, perishability shelf-life caps, MOQ & FIFO waste replay | [`src/decision_engine.py`](src/decision_engine.py) |
| **Sec. 3.5** | SHA-256 hash-chain, Merkle root, tamper-detection test & Solidity `^0.8.20` RBAC contract | [`src/blockchain_ledger.py`](src/blockchain_ledger.py), [`contracts/DecisionLogger.sol`](contracts/DecisionLogger.sol) |
| **Sec. 4.1–4.3** | Automated experiment orchestration, latency/throughput profiling & interactive analytics | [`src/pipeline.py`](src/pipeline.py), [`app.py`](app.py) |
| **Manuscript & Figures** | Automated 300-DPI figure synthesis & revised journal DOCX package | [`scripts/build_revised_journal.py`](scripts/build_revised_journal.py), [`docs/`](docs/) |

---

## Verified Experimental Results

Evaluated across **10,000 transactions**, **50 outlets**, **14 menu items**, and **56 normalized ingredients** over **367 days** (`2024-01-01` to `2025-01-01`) using strict **3-fold chronological rolling-origin validation** (30-day horizon per fold):

### 1. Multi-Model Demand Forecasting Benchmark

| Model | MAE (± Std) | RMSE (± Std) | sMAPE | WAPE | Avg Fold Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EventAwareHGBR** | **258.51 ± 14.15** | **471.13 ± 28.87** | **64.33%** | **44.56%** | 3,040.7 ms |
| **EventAwareLSTM** *(Dual-Branch PyTorch)* | 334.07 ± 12.31 | 524.28 ± 43.06 | 83.11% | 57.63% | 15,209.9 ms |
| **SARIMA(1,0,1)(1,0,0,7)** | 356.78 ± 19.47 | 566.49 ± 47.49 | 85.14% | 61.50% | 413.2 ms |
| **MovingAverage28** | 360.10 ± 15.48 | 569.44 ± 44.93 | 86.88% | 62.11% | 12.9 ms |
| **SeasonalNaive7** | 442.54 ± 19.65 | 720.81 ± 75.69 | 99.93% | 76.34% | 17.8 ms |

### 2. Operational Impact Replay (FIFO Shelf-Life Aging & MOQ)

| Forecast Model | Fill Rate | Stockout Units | Spoilage Waste Units | Stockout Red. vs MA-28 | Food Waste Red. vs MA-28 | Composite Cost Red. vs MA-28 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EventAwareHGBR** | **98.65%** | **3,468.9** | **12,018.9** | **+54.59%** | **+10.72%** | **+29.60%** |
| **EventAwareLSTM** | 97.96% | 5,257.5 | 13,990.5 | +31.18% | -3.92% *(+4.58% vs SARIMA)* | +12.83% |
| **MovingAverage28** | 97.03% | 7,639.8 | 13,462.2 | 0.00% | 0.00% | 0.00% |
| **SARIMA** | 96.93% | 7,912.3 | 14,662.1 | -3.57% | -8.91% | -5.77% |
| **SeasonalNaive7** | 92.67% | 18,883.5 | 25,799.5 | -147.17% | -91.64% | -110.19% |

<p align="center">
  <img src="outputs/figures/fig2_model_benchmark.png" alt="5-Model RMSE and WAPE Comparison" width="48%"/>
  <img src="outputs/figures/fig5_operational_impact_waste.png" alt="FIFO Stockout and Food Waste Comparison" width="48%"/>
</p>

### 3. System Latency & Cryptographic Integrity Highlights

- **Daily Operational Cycle (non-training):** **725.5 ms** (~0.73 s end-to-end)
- **SHA-256 Ledger Logging (56 blocks):** **5.41 ms** (**10,359 tx/s** local throughput; **1.62 ms** full Merkle verification)
- **Tamper-Detection Self-Test:** **100% detected** (`Payload hash mismatch at block 0`)
- **Consortium EVM Target (`DecisionLogger.sol`):** Solidity `^0.8.20` with `onlyAuthorized` RBAC, ~220k–280k gas/tx (~55–65 tx/s on QBFT 2 s blocks; see [`docs/SMART_CONTRACT_SPEC.md`](docs/SMART_CONTRACT_SPEC.md))

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Adhitya-Januarizky-Hadi-Putra/VeriStock.git
cd VeriStock

# 2. Install dependencies (Python 3.11+ recommended)
python -m pip install -r requirements.txt

# 3. Re-run the full benchmark, FIFO replay, and cryptographic ledger
python -m src.pipeline --horizon 30

# 4. Run automated verification suite (unit + Streamlit AppTest)
python -m pytest -v

# 5. Launch the interactive dashboard
streamlit run app.py
```

On Windows, double-click [`run_app.bat`](run_app.bat).

### Docker Deployment

```bash
cp .env.example .env
docker compose up -d --build
```

---

## Automatic Git Push (Auto-Sync)

This repository includes two built-in auto-push options (while `.gitignore` strictly blocks `.env`, secrets, `.venv`, and temporary uploads):

1. **Auto-Push on Every Commit (Git Hook — already enabled):**
   ```bash
   git config core.hooksPath .githooks
   ```
   Every `git commit` triggers [`.githooks/post-commit`](.githooks/post-commit) to push immediately to `origin main`.

2. **Live File Watcher (Auto-Commit + Auto-Push on Save):**
   Double-click [`start_autopush_watcher.bat`](start_autopush_watcher.bat) or run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/watch_and_autopush.ps1 -DebounceSeconds 12 -Branch main
   ```
   Whenever you edit and save files, the watcher waits 12 seconds (debounce), stages changes, commits with a timestamp, and pushes automatically to GitHub.

---

## Citation

If you use **VeriStock** or its experimental benchmark in academic work, please cite:

```bibtex
@article{putra2026veristock,
  title   = {VeriStock: A Decision-Aware Blockchain Framework for Restaurant Food Supply Chain Management Using Event-Aware LSTM and Gradient Boosting Demand Forecasting},
  author  = {Putra, Adhitya Januarizky Hadi},
  year    = {2026},
  note    = {Open-source implementation available at https://github.com/Adhitya-Januarizky-Hadi-Putra/VeriStock}
}
```

## License

Released under the [MIT License](LICENSE).
