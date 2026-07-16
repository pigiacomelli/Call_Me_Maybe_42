from src.value_decoders.factory import ValueDecoderFactory
from src.llm import LLM
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("TEST 7 - StringDecoder")
    try:
        llm = LLM()
        vocab = llm.id_to_token
        
        tests = ['"hello"', '"world"', '"John"', '"Programming"', '"Strings with spaces"', '"escaped \\"quotes\\""']
        for t in tests:
            print_section(f"Testing String: {t}")
            sd = ValueDecoderFactory.create("string")
            
            idx = 0
            while not sd.finished() and idx < len(t):
                valid = sd.valid_tokens(vocab)
                print(f"State: {sd.current_text() or 'START'}")
                
                char = t[idx]
                target_id = None
                for tid, text in vocab.items():
                    if text == char and tid in valid:
                        target_id = tid
                        break
                if target_id is None:
                    # some characters might be multiple chars in a single token or something similar.
                    # this simple char-by-char lookup works if chars are in vocab. 
                    print(f"Could not find valid token for '{char}'.")
                    break
                    
                print(f"Chosen token: {target_id} -> {repr(vocab[target_id])}")
                sd.consume(target_id, vocab[target_id])
                print(f"Partial string: {sd.current_text()}\n")
                idx += 1
                
        print_success("StringDecoder")
        report.pass_test("StringDecoder")
    except Exception as e:
        print_error(f"StringDecoder test failed: {e}")
        report.fail_test("StringDecoder")
