"""Shared Deriv infrastructure: public WS, demo authentication, proposals, execution, and settlement."""

from src.deriv.authentication import DerivAuthenticator, DerivDemoAccount
from src.deriv.client import DerivAPIError, DerivWebSocketClient, SymbolInfo
from src.deriv.execution import DerivContractExecutor, PurchaseReceipt
from src.deriv.historical import NATIVE_CANDLE_GRANULARITIES, DerivHistoricalFetcher
from src.deriv.live_feed import DerivLiveFeed
from src.deriv.proposals import DerivProposalService, ValidatedProposal, parse_deriv_duration_seconds, seconds_to_deriv_duration
from src.deriv.settlement import ContractSettlement, DerivSettlementTracker

__all__ = [
    "ContractSettlement",
    "DerivAPIError",
    "DerivAuthenticator",
    "DerivContractExecutor",
    "DerivDemoAccount",
    "DerivHistoricalFetcher",
    "DerivLiveFeed",
    "DerivProposalService",
    "DerivSettlementTracker",
    "DerivWebSocketClient",
    "NATIVE_CANDLE_GRANULARITIES",
    "PurchaseReceipt",
    "SymbolInfo",
    "ValidatedProposal",
    "parse_deriv_duration_seconds",
    "seconds_to_deriv_duration",
]
