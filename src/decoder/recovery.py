"""Define replaceable recovery policies for incomplete generations."""

from typing import Protocol


class RecoveryStrategy(Protocol):
    """Return a safe value after constrained generation cannot finish."""

    def recover(self, parameter_type: str, generated_text: str) -> object:
        """Recover a schema-compatible value from incomplete text."""
        ...


class DefaultRecoveryStrategy:
    """Preserve the original deterministic fallback behavior."""

    def recover(self, parameter_type: str, generated_text: str) -> object:
        """Return the existing schema-compatible fallback value."""
        if parameter_type == "string":
            if generated_text.startswith('"'):
                generated_text = generated_text[1:]
            return generated_text + "... [MAX_TOKENS]"
        if parameter_type == "number":
            return 0.0
        if parameter_type == "integer":
            return 0
        if parameter_type == "boolean":
            return False
        raise ValueError(f"Unsupported parameter type: {parameter_type}")
