class DebugReport:
    def __init__(self) -> None:
        self.results: dict[str, str] = {}
        self.total_passed: int = 0
        self.total_failed: int = 0

    def pass_test(self, name: str) -> None:
        self.results[name] = "PASS"
        self.total_passed += 1

    def fail_test(self, name: str) -> None:
        self.results[name] = "FAIL"
        self.total_failed += 1

    def print_report(self) -> None:
        print("\n" + "=" * 60)
        print("DEBUG REPORT")
        print("=" * 60)
        for name, status in self.results.items():
            print(f"{name:.<30} {status}")
        print("\nTotal Passed:", self.total_passed)
        print("Total Failed:", self.total_failed)

report = DebugReport()
