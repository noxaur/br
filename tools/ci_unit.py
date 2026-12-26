"""Run one half of unittest discovery on a two-core CI runner."""
import sys
import unittest


def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


class Loader(unittest.TestLoader):
    def __init__(self, jobs):
        super().__init__()
        self.jobs = jobs

    def discover(self, *args, **kwargs):
        # Partition after discovery so package tests and load_tests hooks
        # participate. Keep each module's classes and fixtures together.
        suite = super().discover(*args, **kwargs)
        return self.suiteClass(test for test in cases(suite)
                               if test.id().startswith("workflow.test_job_") == self.jobs)


if __name__ == "__main__":
    if sys.argv[1:2] not in (["jobs"], ["other"]):
        sys.exit("expected jobs or other followed by unittest discovery arguments")
    unittest.main(module=None, testLoader=Loader(sys.argv.pop(1) == "jobs"))
