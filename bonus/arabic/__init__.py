"""Bonus B1: Classical Computer Vision Arabic Letter Recognition & Word Search Support."""

from .alphabet import (
    ARABIC_28,
    ARABIC_SET,
    LETTER_INFO,
    FAMILY_MEMBERS,
    FAMILIES,
)
from .word_loader import load_arabic_words, normalize_arabic_text
from .segmentation import CellSegmentation, extract_body_and_dots, normalize_binary
from .classifier import ArabicLetterReader

__all__ = [
    "ARABIC_28",
    "ARABIC_SET",
    "LETTER_INFO",
    "FAMILY_MEMBERS",
    "FAMILIES",
    "load_arabic_words",
    "normalize_arabic_text",
    "CellSegmentation",
    "extract_body_and_dots",
    "normalize_binary",
    "ArabicLetterReader",
]
