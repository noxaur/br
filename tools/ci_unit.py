"""Run one half of unittest discovery on a two-core CI runner."""
import sys
import unittest


class Loader(unittest.TestLoader):
    def __init__(self, jobs):
        super().__init__()
        self.jobs = jobs

    def loadTestsFromModule(self, module, *, pattern=None):
        # Keep module and class fixtures together. Let discovery traverse
        # packages in both processes, including any new test modules.
        if not hasattr(module, "__path__"):
            is_job_test = module.__name__.startswith("workflow.test_job_")
            if is_job_test != self.jobs:
                return self.suiteClass()
        return super().loadTestsFromModule(module, pattern=pattern)


if __name__ == "__main__":
    if sys.argv[1:2] not in (["jobs"], ["other"]):
        sys.exit("expected jobs or other followed by unittest discovery arguments")
    unittest.main(module=None, testLoader=Loader(sys.argv.pop(1) == "jobs"))
