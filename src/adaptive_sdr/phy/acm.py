"""Reference adaptive coding/modulation selection from predicted link success."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Profile:
    name: str
    bits_per_symbol: int
    coding: str
    code_rate: float

    def __post_init__(self):
        if not self.name or not self.coding or not isinstance(self.bits_per_symbol,int) or self.bits_per_symbol<1 or not math.isfinite(self.code_rate) or not 0<self.code_rate<=1:
            raise ValueError("invalid profile")

    @property
    def efficiency(self):
        return self.bits_per_symbol*self.code_rate

@dataclass(frozen=True)
class Decision:
    profile: Profile
    success_probability: float
    expected_goodput: float

def select_profile(profiles,probabilities,target_success=0.9):
    """Return best feasible profile or None (outage).
    Probabilities must be supplied by a calibrated model or measurements.
    Goodput is expected information bits per data symbol, excluding overhead.
    """
    profiles=tuple(profiles)
    if not profiles or len({p.name for p in profiles})!=len(profiles):
        raise ValueError("empty or duplicate profiles")
    if not math.isfinite(target_success) or not 0<target_success<=1:
        raise ValueError("invalid reliability target")
    if set(probabilities)!={p.name for p in profiles}:
        raise ValueError("probabilities must match profiles")
    candidates=[]
    for p in profiles:
        q=float(probabilities[p.name])
        if not math.isfinite(q) or not 0<=q<=1:
            raise ValueError("invalid probability")
        if q>=target_success:
            candidates.append(Decision(p,q,p.efficiency*q))
    return max(candidates,key=lambda d:(d.expected_goodput,d.success_probability,d.profile.name),default=None)
