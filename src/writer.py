import json

from src.errors import WriterError


class Writer:
    """
    Writes generated function calls to a JSON file.
    """

    @staticmethod
    def write(
        output_path: str,
        results: list[dict],
    ) -> None:

        try:
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(
                    results,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

        except OSError as exc:
            raise WriterError(
                f"Failed to write output file: {output_path}"
            ) from exc
