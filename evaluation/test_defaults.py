"""Release selection, including legacy and unknown-task safeguards."""
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
from evaluation import configure, DEFAULTS


class DefaultRulesTest(unittest.TestCase):
    def test_routes_all_twenty_tasks(self):
        calls = []
        module = ModuleType('fixture')
        def apply(env, *, task, profile):
            calls.append(task)
            env.evaluation_scoring_profile = profile
        module.apply = apply
        with patch.dict(sys.modules, {'evaluation.supported_placement_v2.placement_rules_v2': module}):
            for task, expected in DEFAULTS['tasks'].items():
                env = configure(SimpleNamespace(), task)
                self.assertEqual(env.evaluation_scoring_profile, expected)
                self.assertEqual(env.evaluation_protocol, 'supported_placement_v2')
        self.assertEqual(len(DEFAULTS['tasks']), 20)
        self.assertEqual(len(calls), 8)

    def test_legacy_and_invalid_selection(self):
        env = configure(SimpleNamespace(), 'table_setting', profile='original')
        self.assertEqual(env.evaluation_scoring_profile, 'original')
        with self.assertRaises(ValueError): configure(env, 'table_setting')
        with self.assertRaises(ValueError): configure(SimpleNamespace(), 'typo')
        with self.assertRaises(ValueError): configure(SimpleNamespace(), 'table_setting', profile='typo')
        with self.assertRaises(ValueError): configure(SimpleNamespace(), 'dishwasher', profile='supported_placement_v2')


if __name__ == '__main__': unittest.main()
