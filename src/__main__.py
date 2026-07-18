"""
Application entry point.
"""

from src.cli import parse_args
from src.decoder import Decoder
from src.generator import Generator
from src.llm import LLM
from src.parser import Parser
from src.selector import Selector
from src.validator import Validator
from src.writer import Writer
from src.models import FunctionCall


def run(
    functions_path: str,
    input_path: str,
    output_path: str,
) -> None:
    """
    Execute the complete pipeline.
    """

    functions = Parser.load_functions(
        functions_path,
    )

    prompts = Parser.load_prompts(
        input_path,
    )

    llm = LLM()

    selector = Selector(llm)

    decoder = Decoder(llm)

    generator = Generator(
        selector=selector,
        decoder=decoder,
    )

    results = generator.generate(
        prompts=prompts,
        functions=functions,
    )

    function_calls = [
        FunctionCall(
            prompt=r["prompt"],
            name=r["name"],
            parameters=r["parameters"]
        ) for r in results
    ]

    Validator.validate(
        results=function_calls,
        functions=functions,
    )

    Writer.write(
        output_path=output_path,
        results=results,
    )


import sys

def main() -> None:
    """
    Application entry point.
    """

    args = parse_args()

    try:
        run(
            functions_path=args.functions_definition,
            input_path=args.input,
            output_path=args.output,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
