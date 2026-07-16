import json
from typing import Any

def print_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"{title}")
    print("=" * 60)

def print_section(title: str) -> None:
    print(f"\n--- {title} ---")

def print_success(message: str) -> None:
    print(f"\nPASS\n")

def print_warning(message: str) -> None:
    print(f"WARN: {message}")

def print_error(message: str) -> None:
    print(f"FAIL: {message}")
    print(f"\nFAIL\n")

def print_table(headers: list[str], rows: list[list[Any]]) -> None:
    if not rows:
        return
    col_widths = [max(len(str(item)) for item in col) for col in zip(headers, *rows)]
    header_row = " | ".join(str(h).ljust(w) for h, w in zip(headers, col_widths))
    print(header_row)
    print("-" * len(header_row))
    for row in rows:
        print(" | ".join(str(item).ljust(w) for item, w in zip(row, col_widths)))

def print_json(data: dict | list) -> None:
    print(json.dumps(data, indent=4))
