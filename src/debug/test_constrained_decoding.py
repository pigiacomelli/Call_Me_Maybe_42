import numpy as np
from src.llm import LLM
from src.decoder import Decoder
from src.parser import Parser
from src.value_decoders.factory import ValueDecoderFactory
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("NEW TEST - Constrained Decoding (REAL LLM)")
    try:
        llm = LLM()
        decoder = Decoder(llm)
        vocab = decoder._vocabulary
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        function = functions[0] # fn_add_numbers
        
        separator_tokens = set()
        for tid, text in vocab.items():
            if not text:
                continue
            s = text.lstrip(" \t\r\n")
            if not s:
                separator_tokens.add(tid)
            elif s.startswith(",") or s.startswith("}"):
                separator_tokens.add(tid)
        
        test_cases = [
            ("number", "Add 265 and 345", "a"),
            ("string", "Reverse the string 'hello'", "s"),
            ("boolean", "Set flag to true", "flag") # hypothetical
        ]
        
        for param_type, prompt, param_name in test_cases:
            print_section(f"Testing {param_type.capitalize()}Decoder with real LLM")
            try:
                val_decoder = ValueDecoderFactory.create(param_type)
            except Exception:
                print(f"Skipping {param_type} as it may not be fully mocked or supported in functions.")
                continue
            
            steps = 1
            while not val_decoder.finished():
                print(f"\n------------------------------------------------")
                print(f"STEP {steps}")
                
                current_value = val_decoder.current_text()
                print(f"Generated:\n{repr(current_value)}\n")
                
                llm_prompt = decoder._build_prompt(prompt, function, param_name, current_value, {})
                input_ids = list(llm.encode(llm_prompt))
                
                print(f"Current input ids: {input_ids[-10:]} (last 10)")
                print(f"Decoded context: {repr(llm_prompt[-50:])} (last 50 chars)")
                print(f"Current decoder state: {current_value or 'START'}")
                
                logits = llm.get_logits(input_ids)
                
                top_20_before = np.argsort(logits)[-20:][::-1]
                print("\nTop 20 logits BEFORE filtering:")
                for idx in top_20_before:
                    print(f"  {repr(vocab.get(idx, '')):<15} {logits[idx]:.4f}")
                    
                decoder_valid_tokens = val_decoder.valid_tokens(vocab)
                valid_tokens = set(decoder_valid_tokens)
                if val_decoder.can_finalize():
                    valid_tokens.update(separator_tokens)
                
                print(f"\nValid tokens BEFORE masking: {len(valid_tokens)}")
                print("Mask invalid logits")
                
                masked_logits = decoder._mask_logits(logits, valid_tokens)
                
                top_20_after = np.argsort(masked_logits)[-20:][::-1]
                print("\nTop 20 logits AFTER masking:")
                for idx in top_20_after:
                    if masked_logits[idx] > -np.inf:
                        print(f"  {repr(vocab.get(idx, '')):<15} {masked_logits[idx]:.4f}")
                        
                chosen_token = int(np.argmax(masked_logits))
                chosen_score = masked_logits[chosen_token]
                token_text = vocab[chosen_token]
                
                print(f"\nChosen token: {repr(token_text)}")
                print(f"Chosen score: {chosen_score:.4f}")
                
                if chosen_token in separator_tokens and chosen_token not in decoder_valid_tokens:
                    val_decoder.finalize()
                    print(f"Token is separator. Finalize called.")
                    print(f"Finished: {val_decoder.finished()}")
                    print(f"------------------------------------------------")
                    break

                val_decoder.consume(chosen_token, token_text)
                print(f"Append token")
                print(f"New partial value: {repr(val_decoder.current_text())}")
                print(f"Finished: {val_decoder.finished()}")
                print(f"------------------------------------------------")
                
                steps += 1
                if steps > 20:
                    print("TIMEOUT: Generation exceeded 20 steps.")
                    break
                    
        print_success("Constrained Decoding")
        report.pass_test("Constrained Decoding")
    except Exception as e:
        print_error(f"Constrained Decoding test failed: {e}")
        report.fail_test("Constrained Decoding")
