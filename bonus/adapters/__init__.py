"""Isolated pipeline adapter reusing `ar_wordsearch.pipeline.Pipeline` without modifying it."""

from .pipeline_adapter import BonusPipeline

__all__ = ["BonusPipeline"]
