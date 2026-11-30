"""Serialize generated function calls to the requested JSON file."""

import json
from pathlib import Path

from src.errors import WriterError


class Writer:
    """Write generated function calls to a JSON file."""

    @staticmethod
    def write(
        output_path: str,
        results: list[dict],
    ) -> None:
        """Create parent directories and write formatted, valid JSON output."""
        try:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            with path.open("w", encoding="utf-8") as file:
                json.dump(
                    results,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )

        except OSError as exc:
            raise WriterError(f"Failed to write output file: {output_path}") from exc
