"""
io_utils.py - Semantic Layer I/O
=================================
Save and reload semantic reranking and boundary-refinement results.

This module keeps the semantic stage outputs on disk so each level can be
reused without recomputing the upstream pipeline. The assembler can then read
the refined highlight results directly.

Public API
----------
	rerank_path = save_step_result(reranked, output_dir, video_stem, "semantic_reranked")
	refine_path = save_step_result(refined, output_dir, video_stem, "semantic_refined")

	rerank_data = load_step_result(rerank_path)
	refine_data = load_step_result(refine_path)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _to_serializable(value: Any) -> Any:
	"""Recursively convert tensors and numpy values into JSON-safe objects."""
	if isinstance(value, torch.Tensor):
		return value.detach().cpu().tolist()
	if isinstance(value, np.ndarray):
		return value.tolist()
	if isinstance(value, np.generic):
		return value.item()
	if isinstance(value, dict):
		return {key: _to_serializable(item) for key, item in value.items()}
	if isinstance(value, list):
		return [_to_serializable(item) for item in value]
	if isinstance(value, tuple):
		return [_to_serializable(item) for item in value]
	return value


def _build_path(output_dir: str, video_stem: str, step_name: str) -> str:
	os.makedirs(output_dir, exist_ok=True)
	return os.path.join(output_dir, f"{video_stem}_{step_name}.json")


def save_step_result(
	result: Any,
	output_dir: str,
	video_stem: str,
	step_name: str,
	metadata: dict | None = None,
	verbose: bool = True,
) -> str:
	"""
	Save a semantic stage result to JSON.

	Parameters
	----------
	result      : list[dict] or dict produced by a semantic stage
	output_dir  : directory to write the file
	video_stem  : base filename without extension
	step_name   : semantic stage label, for example:
				  'semantic_reranked', 'semantic_refined', 'deduplicated'
	metadata    : optional extra information to persist alongside the result
	verbose     : print a confirmation message

	Returns
	-------
	Path to the saved JSON file.
	"""
	path = _build_path(output_dir, video_stem, step_name)

	payload = {
		"video_stem": video_stem,
		"step_name": step_name,
		"count": len(result) if hasattr(result, "__len__") else None,
		"metadata": _to_serializable(metadata or {}),
		"result": _to_serializable(result),
	}

	with open(path, "w", encoding="utf-8") as handle:
		json.dump(payload, handle, indent=2, ensure_ascii=True)

	if verbose:
		count = payload["count"] if payload["count"] is not None else "unknown"
		print(f"✓ Saved {step_name} ({count}) → {path}")

	return path


def load_step_result(path: str) -> dict:
	"""
	Load a semantic stage result from JSON.

	Returns the full payload produced by save_step_result().
	"""
	with open(path, "r", encoding="utf-8") as handle:
		return json.load(handle)


def list_results(
	output_dir: str,
	video_stem: str | None = None,
	step_name: str | None = None,
) -> list[str]:
	"""
	List saved semantic result files.

	Filters by video stem and/or step name when provided.
	"""
	base = Path(output_dir)
	if not base.exists():
		return []

	matches: list[str] = []
	for path in sorted(base.glob("*.json")):
		name = path.name
		if video_stem and not name.startswith(f"{video_stem}_"):
			continue
		if step_name and f"_{step_name}.json" not in name:
			continue
		matches.append(str(path))
	return matches


def save_reranked_results(
	reranked_results: list[dict],
	output_dir: str,
	video_stem: str,
	metadata: dict | None = None,
	verbose: bool = True,
) -> str:
	"""Convenience wrapper for semantic reranking outputs."""
	return save_step_result(
		reranked_results,
		output_dir,
		video_stem,
		"semantic_reranked",
		metadata=metadata,
		verbose=verbose,
	)


def save_refined_results(
	refined_results: list[dict],
	output_dir: str,
	video_stem: str,
	metadata: dict | None = None,
	verbose: bool = True,
) -> str:
	"""Convenience wrapper for temporal refinement outputs."""
	return save_step_result(
		refined_results,
		output_dir,
		video_stem,
		"semantic_refined",
		metadata=metadata,
		verbose=verbose,
	)


def load_reranked_results(path: str) -> list[dict]:
	"""Load semantic reranking outputs and return the saved result list."""
	payload = load_step_result(path)
	return payload.get("result", [])


def load_refined_results(path: str) -> list[dict]:
	"""Load semantic refinement outputs and return the saved result list."""
	payload = load_step_result(path)
	return payload.get("result", [])
