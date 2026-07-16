import json
import numpy as np
from src.decoder import Decoder
from src.llm import LLM
from src.parser import Parser
from src.debug.printer import print_header, print_section, print_success, print_error, print_json
from src.debug.report import report
from src.value_decoders.factory import ValueDecoderFactory

def run_test() -> None:
    print_header("TEST 9 - Decoder")
    try:
        llm = LLM()
        decoder = Decoder(llm)
        vocab = decoder._vocabulary
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        function = functions[0]
        prompt = "Add 40 and 2"
        
        print_section("Generate entire JSON object manually tracking FSM/Decoder logic")
        
        result = {
            "prompt": prompt,
            "name": function.name,
            "parameters": {},
        }
        
        for param_name, param in function.parameters.items():
            print(f"\n--- Generating parameter: {param_name} ({param.type}) ---")
            
            val_decoder = ValueDecoderFactory.create(param.type)
            
            steps = 0
            while not val_decoder.finished():
                llm_prompt = decoder._build_prompt(prompt, function, param_name, val_decoder.current_text())
                input_ids = list(llm.encode(llm_prompt))
                logits = llm.get_logits(input_ids)
                valid_tokens = val_decoder.valid_tokens(vocab)
                masked_logits = decoder._mask_logits(logits, valid_tokens)
                token_id = int(np.argmax(masked_logits))
                token_text = vocab[token_id]
                
                print(f"\nCurrent JSON:")
                print_json(result)
                print(f"Current FSM state: {val_decoder.current_text() or 'START'}")
                print(f"Current parameter: {param_name}")
                print(f"Current decoder: {type(val_decoder).__name__}")
                print(f"Current valid tokens count: {len(valid_tokens)}")
                print(f"Current chosen token: {repr(token_text)}")
                
                val_decoder.consume(token_id, token_text)
                steps += 1
                if steps > 20:
                    print("Loop detected, breaking.")
                    break
                
            result["parameters"][param_name] = val_decoder.value() if val_decoder.finished() else None
            
        print_section("Final Result")
        print_json(result)
        
        print_success("Decoder")
        report.pass_test("Decoder")
    except Exception as e:
        print_error(f"Decoder test failed: {e}")
        report.fail_test("Decoder")
