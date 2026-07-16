import numpy as np
from src.llm import LLM
from src.debug.printer import print_header, print_section, print_success, print_error, print_table
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 2 - LLM")
    try:
        llm = LLM()
        print("Model loaded")
        vocab = llm.id_to_token
        print(f"Vocabulary size: {len(vocab)}")
        
        print_section("Generate logits from simple prompt")
        prompt = "Hello, world!"
        ids = list(llm.encode(prompt))
        print(f"Encoded IDs: {ids}")
        
        logits = llm.get_logits(ids)
        print("get_logits works")
        
        print_section("Top 20 logits")
        top_indices = np.argsort(logits)[-20:][::-1]
        rows = []
        for idx in top_indices:
            rows.append([idx, f"{logits[idx]:.4f}", repr(vocab.get(idx, ""))])
        print_table(["ID", "Score", "Decoded Token"], rows)
        
        print_success("LLM")
        report.pass_test("LLM")
    except Exception as e:
        print_error(f"LLM test failed: {e}")
        report.fail_test("LLM")
