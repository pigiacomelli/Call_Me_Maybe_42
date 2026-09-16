"""Create constrained decoders for supported schema parameter types."""

from src.value_decoders.base import ValueDecoder
from src.value_decoders.integer_decoder import IntegerDecoder
from src.value_decoders.number_decoder import NumberDecoder
from src.value_decoders.string_decoder import StringDecoder
from src.value_decoders.boolean_decoder import BooleanDecoder


class ValueDecoderFactory:
    """Build a value decoder from a parameter type and semantic name."""

    @staticmethod
    def create(
        parameter_type: str,
    ) -> ValueDecoder:
        """Return a decoder suitable for the supplied parameter definition."""
        if parameter_type == "number":
            return NumberDecoder()

        if parameter_type == "integer":
            return IntegerDecoder()

        if parameter_type == "string":
            return StringDecoder()

        if parameter_type == "boolean":
            return BooleanDecoder()

        raise ValueError(f"Unsupported parameter type: {parameter_type}")
