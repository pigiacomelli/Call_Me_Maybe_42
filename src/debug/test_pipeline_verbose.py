import json
import numpy as np
from src.decoder import Decoder
from src.llm import LLM
from src.parser import Parser
from src.selector import Selector
from src.value_decoders.factory import ValueDecoderFactory
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("NEW TEST - Pipeline Verbose")
    try:
        llm = LLM()
        decoder = Decoder(llm)
        selector = Selector(llm)
        vocab = decoder._vocabulary
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        prompts = Parser.load_prompts("data/input/function_calling_tests.json")
        
        for p in prompts[:2]:
            print_section(f"Processing Prompt: {p.prompt}")
            
            print("Prompt\n↓")
            print("Selector\n↓")
            
            selected_func = selector.select(p.prompt, functions)
            print(f"Function: {selected_func.name}\n↓")
            
            result = {
                "prompt": p.prompt,
                "name": selected_func.name,
                "parameters": {}
            }
            
            for param_name, param_def in selected_func.parameters.items():
                print(f"Parameter: {param_name}\n↓")
                print(f"Decoder type: {param_def.type}\n↓")
                
                try:
                    val_decoder = ValueDecoderFactory.create(param_def.type)
                except Exception:
                    print(f"Skipping parameter {param_name} with type {param_def.type}")
                    continue
                
                steps = 1
                while not val_decoder.finished():
                    llm_prompt = decoder._build_prompt(p.prompt, selected_func, param_name, val_decoder.current_text(), result["parameters"])
                    input_ids = list(llm.encode(llm_prompt))
                    logits = llm.get_logits(input_ids)
                    decoder_valid_tokens = val_decoder.valid_tokens(vocab)
                    
                    valid_tokens = set(decoder_valid_tokens)
                    if val_decoder.can_finalize():
                        separator_tokens = set()
                        for tid, text in vocab.items():
                            if not text: continue
                            s = text.lstrip(" \t\r\n")
                            if not s or s.startswith(",") or s.startswith("}"):
                                separator_tokens.add(tid)
                        valid_tokens.update(separator_tokens)
                        
                    masked = decoder._mask_logits(logits, valid_tokens)
                    chosen_id = int(np.argmax(masked))
                    chosen_text = vocab[chosen_id]
                    
                    if chosen_id not in decoder_valid_tokens:
                        val_decoder.finalize()
                        break

                    print(f"Generated token [{steps}]: {repr(chosen_text)} (Score: {masked[chosen_id]:.4f})\n↓")
                    val_decoder.consume(chosen_id, chosen_text)
                    steps += 1
                    
                    if steps > 20:
                        print("LOOP DETECTED, aborting parameter generation.\n↓")
                        break
                        
                result["parameters"][param_name] = val_decoder.value() if val_decoder.finished() else val_decoder.current_text()
                
                print(f"Partial JSON:\n{json.dumps(result, indent=4)}\n↓")
                
            print(f"Final JSON:\n{json.dumps(result, indent=4)}\n")
            
        print_success("Pipeline Verbose")
        report.pass_test("Pipeline Verbose")
    except Exception as e:
        print_error(f"Pipeline Verbose test failed: {e}")
        report.fail_test("Pipeline Verbose")
