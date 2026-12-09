"""Regression checks for required cap closure and roll-independent battery scoring."""
from types import SimpleNamespace
import unittest
from evaluation import configure

class BatteryRulesTest(unittest.TestCase):
    def env(self, inside=True, polarity=1., lid=True, upright=0.):
        e=SimpleNamespace(_battery_in_slot=lambda:inside, _polarity_alignment=lambda:polarity,
            polarity_alignment_thresh=.7, _lid_closed=lambda:lid, _right_side_up=lambda:upright,
            right_side_up_thresh=.7)
        e._check_success=lambda: inside and polarity>=.7 and lid and upright>=.7
        e._check_success_original=e._check_success
        return e
    def test_roll_allowed_and_conditions_required(self):
        for upright in (-1.,0.,1.):
            e=configure(self.env(upright=upright),'battery_orientation')
            self.assertTrue(e._check_success())
        for changes in ({'lid':False},{'inside':False},{'polarity':-1.},{'polarity':.699}):
            e=configure(self.env(**changes),'battery_orientation')
            self.assertFalse(e._check_success())
        self.assertTrue(configure(self.env(polarity=.7),'battery_orientation')._check_success())
    def test_legacy_and_wrong_task(self):
        self.assertFalse(configure(self.env(),'battery_orientation',profile='original')._check_success())
        with self.assertRaises(ValueError):configure(self.env(),'dishwasher',profile='battery_main_axis_v2')
        with self.assertRaises(ValueError):configure(self.env(),'battery_orientation',profile='supported_placement_v2')

if __name__=='__main__':unittest.main()
