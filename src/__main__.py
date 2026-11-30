"""Provide the command-line application entry point."""

import sys

from src.cli import parse_args
from src.decoder import Decoder
from src.decoder.generation_trace import print_generation_event
from src.generator import Generator
from src.llm import LLM
from src.models import FunctionCall
from src.parser import Parser
from src.selector import Selector
from src.validator import Validator
from src.writer import Writer


def run(
    functions_path: str,
    input_path: str,
    output_path: str,
    trace: bool = False,
) -> None:
    """Execute the complete function-calling pipeline."""
    functions = Parser.load_functions(functions_path)
    prompts = Parser.load_prompts(input_path)
    llm = LLM()
    observer = print_generation_event if trace else None
    generator = Generator(
        selector=Selector(llm),
        decoder=Decoder(llm, observer=observer),
    )
    results = generator.generate(prompts=prompts, functions=functions)
    function_calls = [FunctionCall.model_validate(result) for result in results]
    Validator.validate(results=function_calls, functions=functions)
    Writer.write(output_path=output_path, results=results)


def main() -> None:
    """Parse arguments and run the application with graceful error reporting."""
    args = parse_args()
    try:
        run(
            functions_path=args.functions_definition,
            input_path=args.input,
            output_path=args.output,
            trace=args.trace,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
