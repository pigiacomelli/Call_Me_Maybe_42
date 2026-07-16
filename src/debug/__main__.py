from src.debug.report import report
from src.debug import (
    test_constrained_decoding,
    test_selector_verbose,
    test_logits_mask,
    test_pipeline_verbose
)

def main():
    test_constrained_decoding.run_test()
    test_selector_verbose.run_test()
    test_logits_mask.run_test()
    test_pipeline_verbose.run_test()
    
    report.print_report()

if __name__ == "__main__":
    main()
