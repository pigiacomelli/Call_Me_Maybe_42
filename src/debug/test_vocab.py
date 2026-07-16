from src.llm import LLM
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 1 - Vocabulary")
    try:
        llm = LLM()
        vocab = llm.id_to_token
        print_section("Vocabulary size")
        print(len(vocab))
        
        print_section("First 20 tokens")
        for i in range(min(20, len(vocab))):
            print(f"{i}: {repr(vocab.get(i, ''))}")
            
        print_section("Last 20 tokens")
        last_keys = sorted(vocab.keys())[-20:]
        for k in last_keys:
            print(f"{k}: {repr(vocab.get(k, ''))}")
            
        print_section("Verify encode/decode consistency")
        test_strings = ["{", "}", ":", ",", '"', "true", "false", "null", "123", "45.6", '"hello"']
        for text in test_strings:
            ids = list(llm.encode(text))
            decoded = "".join([vocab.get(i, "") for i in ids])
            print(f"Original: {repr(text)}\nIDs: {ids}\nDecoded: {repr(decoded)}\n")
            
        print_success("Vocabulary")
        report.pass_test("Vocabulary")
    except Exception as e:
        print_error(f"Vocabulary test failed: {e}")
        report.fail_test("Vocabulary")
