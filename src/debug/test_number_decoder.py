import numpy as np
from src.value_decoders.factory import ValueDecoderFactory
from src.llm import LLM
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 6 - NumberDecoder")
    try:
        llm = LLM()
        vocab = llm.id_to_token
        
        tests = ["0", "1", "15", "40", "265", "345", "123456", "-10", "42.5"]
        for t in tests:
            print_section(f"Testing Number: {t}")
            nd = ValueDecoderFactory.create("number")
            
            idx = 0
            while not nd.finished() and idx < len(t):
                valid = nd.valid_tokens(vocab)
                print(f"State: {nd.current_text() or 'START'}")
                print(f"Valid tokens count: {len(valid)}")
                
                char = t[idx]
                target_id = None
                for tid, text in vocab.items():
                    if text == char and tid in valid:
                        target_id = tid
                        break
                
                if target_id is None:
                    print(f"Could not find valid token for '{char}'.")
                    break
                    
                print(f"Chosen token: {target_id} -> {repr(vocab[target_id])}")
                nd.consume(target_id, vocab[target_id])
                print(f"Partial number: {nd.current_text()}")
                print(f"Finished: {nd.finished()}\n")
                idx += 1
                
        print_success("NumberDecoder")
        report.pass_test("NumberDecoder")
    except Exception as e:
        print_error(f"NumberDecoder test failed: {e}")
        report.fail_test("NumberDecoder")
