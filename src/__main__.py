import json

from src.decoder import Decoder
from src.llm import LLM
from src.models import FunctionDefinition
from src.parser import Parser


def separator(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:

    llm = LLM()
    decoder = Decoder(llm)

    # ------------------------------------------------------------------
    separator("TEST 1 - Vocabulary")

    vocabulary = decoder._vocabulary

    print(f"Vocabulary size: {len(vocabulary)}")

    for token_id in range(10):
        print(f"{token_id:4} -> {vocabulary[token_id]!r}")

    # ------------------------------------------------------------------
    separator("TEST 2 - Load Functions")

    functions = Parser.load_functions(
        "data/input/functions_definition.json"
    )

    print(f"Loaded {len(functions)} functions")

    for function in functions:
        print(function.name)

    # ------------------------------------------------------------------
    separator("TEST 3 - Load Prompts")

    prompts = Parser.load_prompts(
        "data/input/function_calling_tests.json"
    )

    print(f"Loaded {len(prompts)} prompts")

    for prompt in prompts[:5]:
        print(prompt.prompt)

    # ------------------------------------------------------------------
    separator("TEST 4 - Prompt Builder")

    function = functions[0]

    prompt = decoder._build_prompt(
        prompt="Add 40 and 2",
        selected_function=function,
        parameter_name="a",
        generated_value="",
        previous_parameters={},
    )

    print(prompt)

    # ------------------------------------------------------------------
    separator("TEST 5 - Full Decoder")

    result = decoder.decode(
        prompt="Add 40 and 2",
        selected_function=function,
    )

    print(json.dumps(result, indent=4))

    # ------------------------------------------------------------------
    separator("TEST 6 - Every Prompt")

    from src.selector import Selector
    selector = Selector(llm)

    for prompt in prompts:

        print("-" * 60)
        print(prompt.prompt)

        try:
            # 1. Select the correct function dynamically!
            selected = selector.select(prompt.prompt, functions)
            
            # 2. Decode parameters for the selected function
            result = decoder.decode(
                prompt=prompt.prompt,
                selected_function=selected,
            )

            print(json.dumps(result, indent=4))

        except Exception as exc:
            print(exc)

if __name__ == "__main__":
    main()