import unittest
from unittests import ApiTests, LoggerTests, ModelTests

if __name__ == "__main__":
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    suite.addTests(loader.loadTestsFromModule(LoggerTests))
    suite.addTests(loader.loadTestsFromModule(ModelTests))
    suite.addTests(loader.loadTestsFromModule(ApiTests))
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)
