"""Graphify bridge — on-demand codebase knowledge graph for dev-project context.

Stub for Phase 4+. When invoked, this bridge calls the graphify system
to build a queryable knowledge graph from a codebase directory, then
feeds relevant results into the brain's context.

Currently a placeholder — activation is deferred until Graphify is
integrated as a standalone service.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class GraphifyBridge:
    """Bridge to the Graphify codebase knowledge graph.

    Args:
        project_dir: Root directory of the project being analyzed.
    """

    def __init__(self, project_dir: str | Path | None = None) -> None:
        self._project_dir = Path(project_dir).resolve() if project_dir else None

    @property
    def is_available(self) -> bool:
        """Check if Graphify can be invoked (stub — always False for now)."""
        return False

    @property
    def project_dir(self) -> Path | None:
        return self._project_dir

    def query(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Query the codebase graph. Stub — returns empty.

        Real implementation will:
          1. Invoke the graphify pipeline on the project directory
          2. Convert results into a queryable format
          3. Return relevant code nodes (functions, classes, files)
        """
        logger.debug("GraphifyBridge.query(%s) — stub, not yet implemented", query)
        return []

    def get_context_for_prompt(self, query: str) -> str:
        """Build a codebase context string for the brain's system prompt.

        Returns empty string until Graphify is operational.
        """
        results = self.query(query, max_results=5)
        if not results:
            return ""
        parts = ["Relevant codebase context from Graphify:"]
        for r in results:
            parts.append(f"  - {r.get('file', '?')}: {r.get('symbol', '?')} — {r.get('doc', '')}")
        return "\n".join(parts)

    def __repr__(self) -> str:
        return f"GraphifyBridge(project={self._project_dir}, available={self.is_available})"
