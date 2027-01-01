"""Unified desktop application integration layer."""

from .application import PAGE_DEFINITIONS, DesktopPage, UnifiedDesktopApplication
from .runtime import DesktopRuntimeBundle

__all__ = ["PAGE_DEFINITIONS", "DesktopPage", "UnifiedDesktopApplication", "DesktopRuntimeBundle"]
