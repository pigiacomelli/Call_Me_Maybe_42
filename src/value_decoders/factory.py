from src.value_decoders.base import ValueDecoder
from src.value_decoders.number_decoder import NumberDecoder
from src.value_decoders.string_decoder import StringDecoder
from src.value_decoders.boolean_decoder import BooleanDecoder


class ValueDecoderFactory:

    @staticmethod
    def create(parameter_type: str) -> ValueDecoder:
        if parameter_type == "number":
            return NumberDecoder()

        if parameter_type == "string":
            return StringDecoder()

        if parameter_type == "boolean":
            return BooleanDecoder()

        raise ValueError(f"Unsupported parameter type: {parameter_type}")
