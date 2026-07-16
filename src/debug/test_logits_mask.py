import numpy as np
from src.llm import LLM
from src.decoder import Decoder
from src.parser import Parser
from src.value_decoders.factory import ValueDecoderFactory
from src.debug.printer import print_header, print_section, print_success, print_error
from src.debug.report import report

def run_test() -> None:
    print_header("NEW TEST - Mask Debugger")
    try:
        llm = LLM()
        decoder = Decoder(llm)
        vocab = decoder._vocabulary
        
        functions = Parser.load_functions("data/input/functions_definition.json")
        function = functions[0]
        prompt = "Add 265 and 345"
        
        val_decoder = ValueDecoderFactory.create("number")
        
        print_section("Masking Step 1 for NumberDecoder")
        llm_prompt = decoder._build_prompt(prompt, function, "a", val_decoder.current_text(), {})
        input_ids = list(llm.encode(llm_prompt))
        
        logits = llm.get_logits(input_ids)
        valid_tokens = val_decoder.valid_tokens(vocab)
        
        print(f"Vocabulary size: {len(vocab)}")
        
        top_before = np.argsort(logits)[-10:][::-1]
        print("\nTop logits before masking:")
        for idx in top_before:
            print(f"  {repr(vocab.get(idx, '')):<15} {logits[idx]:.4f}")
            
        tokens_removed = len(vocab) - len(valid_tokens)
        print(f"\nTokens removed: {tokens_removed}")
        print(f"Remaining tokens: {len(valid_tokens)}")
        
        masked_logits = decoder._mask_logits(logits, valid_tokens)
        
        top_after = np.argsort(masked_logits)[-10:][::-1]
        print("\nTop logits after masking:")
        for idx in top_after:
            if masked_logits[idx] > -np.inf:
                print(f"  {repr(vocab.get(idx, '')):<15} {masked_logits[idx]:.4f}")
                
        argmax_before = int(np.argmax(logits))
        argmax_after = int(np.argmax(masked_logits))
        
        print(f"\nArgmax before masking: {repr(vocab.get(argmax_before, ''))} (ID: {argmax_before})")
        print(f"Argmax after masking: {repr(vocab.get(argmax_after, ''))} (ID: {argmax_after})")
        
        print("\nReason why top 5 rejected tokens were rejected:")
        rejected_top = [idx for idx in top_before if idx not in valid_tokens][:5]
        for idx in rejected_top:
            token_text = vocab.get(idx, '')
            candidate = val_decoder.current_text() + token_text
            reason = "Failed prefix/state check inside Decoder valid_tokens logic"
            print(f"  Token {repr(token_text)} -> Resulting buffer {repr(candidate)} -> {reason}")
            
        print_success("Mask Debugger")
        report.pass_test("Mask Debugger")
    except Exception as e:
        print_error(f"Mask Debugger test failed: {e}")
        report.fail_test("Mask Debugger")
