"""MAC service contracts and simulation PHY boundary.

Importing the MAC package does not initialize a radio. Runtime classes are
loaded lazily so multimedia contracts can depend on MAC types without a
package-initialization cycle.
"""
from .architecture import (
    DeliveryPolicy, MacLimits, MacService, PhyPort, PhyRxIndication,
    PhyTxRequest, PhyTxResult, ServiceIndication, ServiceRequest, ServiceStatus,
    SubmissionState,
)

__all__ = [
    "DeliveryPolicy", "MacLimits", "MacService", "PhyPort",
    "PhyRxIndication", "PhyTxRequest", "PhyTxResult", "ServiceIndication",
    "ServiceRequest", "ServiceStatus", "SubmissionState",
    "MacNodeRuntime", "MacRuntimeSnapshot", "UhdMacRuntime",
]


def __getattr__(name):
    if name in {"MacNodeRuntime", "MacRuntimeSnapshot", "UhdMacRuntime"}:
        from .runtime import MacNodeRuntime, MacRuntimeSnapshot, UhdMacRuntime
        return {
            "MacNodeRuntime": MacNodeRuntime,
            "MacRuntimeSnapshot": MacRuntimeSnapshot,
            "UhdMacRuntime": UhdMacRuntime,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
