"""
Data loader for the RAG application.

This module provides functions to load preprocessed legal segments from
JSONL files. Each line of the JSONL file should contain a JSON object
with the fields produced by the preprocessing pipeline.
"""

from __future__ import annotations

import json
from typing import List, Dict


def load_jsonl_file(path: str) -> List[Dict[str, str]]:
    """Load a JSON Lines file and return a list of dictionaries.

    Parameters
    ----------
    path : str
        Path to the JSONL file.

    Returns
    -------
    List[Dict[str, str]]
        A list of segment dictionaries.
    """
    segments: List[Dict[str, str]] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}")
            segments.append(obj)
    return segments


def load_segments(paths: List[str]) -> List[Dict[str, str]]:
    """Load and combine segments from a list of JSONL files.

    Parameters
    ----------
    paths : List[str]
        A list of file paths to JSON Lines files containing preprocessed
        segments. Each file must contain one JSON object per line.

    Returns
    -------
    List[Dict[str, str]]
        Combined list of all segments from the provided files.
    """
    corpus: List[Dict[str, str]] = []
    for path in paths:
        if not path:
            continue
        segments = load_jsonl_file(path)
        corpus.extend(segments)
    return corpus