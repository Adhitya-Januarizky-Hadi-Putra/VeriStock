# Smart Contract Technical Specification — `DecisionLogger.sol`

## 1. Platform & Deployment Specification

| Parameter | Specification |
| :--- | :--- |
| Smart Contract Language | Solidity `^0.8.20` (built-in arithmetic overflow/underflow checks) |
| Target Execution Layer | EVM-compatible permissioned / consortium networks (Hyperledger Besu IBFT 2.0 / QBFT, Polygon PoS, or local Ganache/Hardhat) |
| Consensus Mechanism (Recommended Production) | Proof-of-Authority (QBFT / IBFT 2.0) for deterministic finality (~2 s block time, zero volatile gas fees) |
| Off-Chain / On-Chain Storage Split | Raw POS/ERP transaction datasets remain off-chain; only compact `DecisionRecord` structs and 32-byte SHA-256 digests (`dataHash`) are persisted on-chain |
| Access Control | Role-based access control (`owner` + `authorizedLoggers` mapping enforced via `onlyAuthorized` modifier) |
| Duplicate Protection | `mapping(bytes32 => bool) public recordedHashes` prevents replay or duplicate logging |

## 2. On-Chain Data Schema (`struct DecisionRecord`)

All fractional inventory quantities are encoded as unsigned 256-bit fixed-point integers scaled by $10^3$ (`SCALE_FACTOR = 1000`) to preserve 3 decimal places without floating-point nondeterminism:

- `predictionId` (`string`): Unique identifier linking the decision to a specific forecast run and fold.
- `ingredientId` (`string`): Normalized ingredient identifier mapped from BOM conversion.
- `predictedDemandScaled` (`uint256`): Forecasted horizon requirement ($\times 10^3$).
- `availableStockScaled` (`uint256`): Snapshot of available stock at decision time ($\times 10^3$).
- `safetyStockScaled` (`uint256`): Variability-adjusted safety stock ($\times 10^3$).
- `reorderPointScaled` (`uint256`): Computed reorder point ($\times 10^3$).
- `recommendedOrderScaled` (`uint256`): Constraint-adjusted order quantity ($\times 10^3$).
- `leadTimeDays` (`uint16`): Supplier delivery lead time in days.
- `shelfLifeDays` (`uint16`): Ingredient shelf life in days (perishability cap parameter).
- `moqScaled` (`uint256`): Supplier Minimum Order Quantity ($\times 10^3$).
- `decisionStatus` (`string`): `"RESTOCK"`, `"NO_RESTOCK"`, or `"CAPPED_PERISHABLE"`.
- `modelVersion` (`string`): Model identifier (e.g., `"EventAwareHGBR"`, `"EventAwareLSTM"`).
- `dataHash` (`bytes32`): SHA-256 digest of the canonical off-chain JSON payload.
- `previousRecordHash` (`bytes32`): Cryptographic link to the preceding `DecisionRecord.dataHash`.
- `recordedBy` (`address`): Authorized wallet address that signed the transaction.
- `timestamp` (`uint256`): On-chain block timestamp (`block.timestamp`).

## 3. Execution Function Logic (`recordDecision`)

1. **Authorization Guard (`onlyAuthorized`)**: Rejects any caller not registered as `owner` or in `authorizedLoggers`.
2. **Input & Replay Validation**: Verifies non-empty `predictionId`, non-empty `ingredientId`, non-zero `dataHash`, and `!recordedHashes[dataHash]`.
3. **Hash Chaining**: Links `previousRecordHash` to the last stored record's `dataHash` (or `bytes32(0)` for genesis).
4. **State Persistence**: Appends `DecisionRecord` to `decisions[]` and sets `recordedHashes[dataHash] = true`.
5. **Event Emission**: Emits indexed `DecisionRecorded(...)` event for lightweight off-chain dashboard indexing.

## 4. Estimated Gas & Throughput Profile

- **Per-record `recordDecision(...)` gas usage**: ~220,000–280,000 gas (depending on string lengths).
- **Private Consortium EVM (QBFT, 30M gas/block, 2 s block time)**: Up to ~55–65 single-record transactions per second; logging a full daily restaurant replenishment batch (56 ingredients) completes within a single 2-second block (~0.0005 USD equivalent on L2/sidechains, or zero fee on private Besu/QBFT).
- **Local Tamper-Evident Hash-Chain Mode (`src/blockchain_ledger.py`)**: Measured empirically at ~0.09 ms/block (>10,000 records/sec) with 1.5 ms full-chain + Merkle root verification.
