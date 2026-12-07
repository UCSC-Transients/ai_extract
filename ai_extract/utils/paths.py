"""Resolve dataset file paths (mixed obs ID zero-padding)."""
from __future__ import annotations

import os
import re


def resolve_data_path(root_dir: str, rel_path: str) -> str:
    """
    Resolve paths when datasets mix obs IDs with different zero-padding
    (e.g. obs936b.fits vs obs0936b.fits vs obs0001b.fits).
    """
    full = os.path.join(root_dir, rel_path)
    if os.path.exists(full):
        return full

    rel_norm = os.path.normpath(rel_path)
    legacy_token = f"spectra{os.sep}truth_spectra{os.sep}"
    if legacy_token in rel_norm:
        rel_alt = rel_norm.replace(legacy_token, f"truth_spectra{os.sep}")
        full_alt = os.path.join(root_dir, rel_alt)
        if os.path.exists(full_alt):
            return full_alt

    dir_part = os.path.dirname(rel_norm)
    base = os.path.basename(rel_norm)
    m = re.match(r"^(obs)(\d+)([br])(\.[^/]+)$", base, flags=re.IGNORECASE)
    if not m:
        raise FileNotFoundError(full)

    prefix, digits, arm, ext = m.groups()
    digits_int = int(digits)
    candidates = []
    for cand_digits in (str(digits_int), f"{digits_int:03d}", f"{digits_int:04d}"):
        cand_base = f"{prefix}{cand_digits}{arm}{ext}"
        cand_rel = os.path.join(dir_part, cand_base) if dir_part else cand_base
        cand_full = os.path.join(root_dir, cand_rel)
        if cand_full not in candidates:
            candidates.append(cand_full)

    for cand_full in candidates:
        if os.path.exists(cand_full):
            return cand_full

    raise FileNotFoundError(full)
