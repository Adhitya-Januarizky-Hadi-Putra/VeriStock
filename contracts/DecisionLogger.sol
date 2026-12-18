// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title DecisionLogger
 * @notice Decision-aware smart contract for recording and verifying AI-driven
 *         restaurant inventory restocking decisions on EVM-compatible networks.
 * @dev Only compact decision parameters and cryptographic SHA-256 hashes are
 *      stored on-chain; raw POS/ERP transaction tables remain off-chain.
 */
contract DecisionLogger {
    address public owner;
    mapping(address => bool) public authorizedLoggers;

    struct DecisionRecord {
        string predictionId;
        string ingredientId;
        uint256 predictedDemandScaled;   // scaled by 1e3
        uint256 availableStockScaled;    // scaled by 1e3
        uint256 safetyStockScaled;       // scaled by 1e3
        uint256 reorderPointScaled;      // scaled by 1e3
        uint256 recommendedOrderScaled;  // scaled by 1e3
        uint16 leadTimeDays;
        uint16 shelfLifeDays;
        uint256 moqScaled;               // scaled by 1e3
        string decisionStatus;           // "RESTOCK" | "NO_RESTOCK" | "CAPPED_PERISHABLE"
        string modelVersion;             // e.g., "EventAwareLSTM-v2" or "EventAwareHGBR-v2"
        bytes32 dataHash;                // SHA-256 of canonical off-chain payload
        bytes32 previousRecordHash;      // Chained integrity link
        address recordedBy;
        uint256 timestamp;
    }

    DecisionRecord[] public decisions;
    mapping(bytes32 => bool) public recordedHashes;

    event LoggerAuthorizationUpdated(address indexed account, bool authorized);
    event DecisionRecorded(
        uint256 indexed recordIndex,
        string predictionId,
        string ingredientId,
        string decisionStatus,
        uint256 recommendedOrderScaled,
        bytes32 indexed dataHash,
        bytes32 previousRecordHash,
        address indexed recordedBy,
        uint256 timestamp
    );

    modifier onlyOwner() {
        require(msg.sender == owner, "DecisionLogger: caller is not owner");
        _;
    }

    modifier onlyAuthorized() {
        require(
            msg.sender == owner || authorizedLoggers[msg.sender],
            "DecisionLogger: caller is not authorized"
        );
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedLoggers[msg.sender] = true;
        emit LoggerAuthorizationUpdated(msg.sender, true);
    }

    function setAuthorizedLogger(address account, bool authorized) external onlyOwner {
        require(account != address(0), "DecisionLogger: zero address");
        authorizedLoggers[account] = authorized;
        emit LoggerAuthorizationUpdated(account, authorized);
    }

    function recordDecision(
        string calldata predictionId,
        string calldata ingredientId,
        uint256 predictedDemandScaled,
        uint256 availableStockScaled,
        uint256 safetyStockScaled,
        uint256 reorderPointScaled,
        uint256 recommendedOrderScaled,
        uint16 leadTimeDays,
        uint16 shelfLifeDays,
        uint256 moqScaled,
        string calldata decisionStatus,
        string calldata modelVersion,
        bytes32 dataHash
    ) external onlyAuthorized returns (uint256 recordIndex) {
        require(bytes(predictionId).length > 0, "DecisionLogger: empty predictionId");
        require(bytes(ingredientId).length > 0, "DecisionLogger: empty ingredientId");
        require(dataHash != bytes32(0), "DecisionLogger: zero dataHash");
        require(!recordedHashes[dataHash], "DecisionLogger: duplicate decision hash");

        bytes32 prevHash = decisions.length == 0
            ? bytes32(0)
            : decisions[decisions.length - 1].dataHash;

        recordIndex = decisions.length;
        decisions.push(
            DecisionRecord({
                predictionId: predictionId,
                ingredientId: ingredientId,
                predictedDemandScaled: predictedDemandScaled,
                availableStockScaled: availableStockScaled,
                safetyStockScaled: safetyStockScaled,
                reorderPointScaled: reorderPointScaled,
                recommendedOrderScaled: recommendedOrderScaled,
                leadTimeDays: leadTimeDays,
                shelfLifeDays: shelfLifeDays,
                moqScaled: moqScaled,
                decisionStatus: decisionStatus,
                modelVersion: modelVersion,
                dataHash: dataHash,
                previousRecordHash: prevHash,
                recordedBy: msg.sender,
                timestamp: block.timestamp
            })
        );
        recordedHashes[dataHash] = true;

        emit DecisionRecorded(
            recordIndex,
            predictionId,
            ingredientId,
            decisionStatus,
            recommendedOrderScaled,
            dataHash,
            prevHash,
            msg.sender,
            block.timestamp
        );
    }

    function verifyRecordHash(uint256 index, bytes32 expectedHash) external view returns (bool) {
        if (index >= decisions.length) {
            return false;
        }
        return decisions[index].dataHash == expectedHash;
    }

    function getDecisionCount() external view returns (uint256) {
        return decisions.length;
    }
}
