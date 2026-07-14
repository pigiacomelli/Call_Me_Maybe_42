from src.llm import LLM
from src.parser import load_functions


FUNCTIONS_PATH = "data/input/functions_definition.json"


def inspect_tokenization(llm: LLM, text: str) -> None:
    ids = list(llm.encode(text))

    print("=" * 60)
    print(f"TEXT    : {repr(text)}")
    print(f"TOKENS  : {ids}")
    print(f"TOTAL   : {len(ids)}")


def main():

    llm = LLM()

    print("\nJSON TOKENS\n")

    for token in [
        "{",
        "}",
        ":",
        ",",
        "\"",
        "true",
        "false",
        "null",
        "0",
        "42",
        "3.14",
        "-10",
    ]:
        inspect_tokenization(llm, token)

    print("\nFUNCTION DEFINITIONS\n")

    functions = load_functions(FUNCTIONS_PATH)

    for function in functions:

        print("\n" + "#" * 70)
        print(f"FUNCTION: {function.name}")

        inspect_tokenization(llm, function.name)

        print("\nParameters:")

        for parameter in function.parameters.keys():
            inspect_tokenization(
                llm,
                f'"{parameter}"',
            )


if __name__ == "__main__":
    main()