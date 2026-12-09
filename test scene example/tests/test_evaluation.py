"""Check reporting semantics without claiming robot task success."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from horizonlogic_eval import __main__ as cli


class EvaluationReportingTest(unittest.TestCase):
    def test_transient_success_errors_denominator_and_fresh_policy(self):
        paths = [cli.PACKAGE / 'scenes' / 'dishwasher' / f'scene_{i:03d}' for i in range(3)]
        factories = []
        received = []

        def factory():
            factories.append(object())
            def policy(observation):
                received.append(observation)
                self.assertEqual(observation, {'task': 'visible instruction'})
                return [0]
            return policy

        class Scene:
            def __init__(self, path, max_steps, verify):
                self.index = paths.index(path)
                self.steps = 0
                self.maximum = max_steps
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def reset(self): return {'task': 'visible instruction'}, {'seed': 'evaluator-only'}
            def step(self, action):
                self.steps += 1
                if self.index == 1:
                    raise RuntimeError('diagnostic controller failure')
                success = self.index == 2 or self.steps == 1
                return ({'task': 'visible instruction'}, 0, False,
                        self.steps == self.maximum,
                        {'success': success, 'ever_success': True, 'steps': self.steps})

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'results.json'
            args = SimpleNamespace(output=output, policy='fixture:factory', task='dishwasher', max_steps=2)
            with patch.object(cli, 'verify_package'), patch.object(cli, 'digest', return_value='manifest'), \
                 patch.object(cli, 'scenes', return_value=paths), patch.object(cli, 'TestScene', Scene), \
                 patch.object(cli.importlib, 'import_module', return_value=SimpleNamespace(factory=factory)):
                cli.evaluate(args)
                with self.assertRaises(FileExistsError): cli.evaluate(args)
            report = json.loads(output.read_text())
        self.assertEqual(len(factories), 3)
        self.assertEqual(len(received), 5)
        self.assertTrue(report['complete'])
        self.assertEqual(report['scoring_protocol'], 'supported_placement_v2')
        self.assertEqual(report['scoring_profile'], 'original')
        self.assertEqual(report['successful_scenes'], 1)
        self.assertAlmostEqual(report['success_rate_over_requested_scenes'], 1/3)
        first, failed, final = report['episodes']
        self.assertTrue(first['ever_success'])
        self.assertFalse(first['final_success'])
        self.assertEqual(first['steps'], 2)
        self.assertEqual(failed['stop_reason'], 'error')
        self.assertFalse(failed['final_success'])
        self.assertTrue(final['final_success'])


if __name__ == '__main__':
    unittest.main()
