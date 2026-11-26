"""Protection against spreadsheet formula (CSV) injection.

Cells beginning with ``=``, ``+``, ``-``, ``@``, tab or carriage return can be
executed as formulas by spreadsheet software. Such text cells are prefixed
with a single quote. Genuine numbers (including negatives) are left intact.
"""

from __future__ import annotations

from typing import Any

DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_cell(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    text = str(value)
    if text.startswith(DANGEROUS_PREFIXES):
        try:
            float(text)
            return text  # a plain number such as "-3.5" is safe
        except ValueError:
            return "'" + text
    return text


def sanitize_row(row: list[Any]) -> list[Any]:
    return [sanitize_cell(v) for v in row]
