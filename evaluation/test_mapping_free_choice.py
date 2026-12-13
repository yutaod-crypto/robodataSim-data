"""Exercise actual native memory histories with the versioned assignment amendment."""
import ast,copy,itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from evaluation.mapping_free_choice_v1 import apply,chosen_mapping,PROFILE
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'test scene example/runtime/custom_tasks/mapping_memory/envs/mapping.py'
tree=ast.parse(SOURCE.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MappingHistory')
ns={'copy':copy};exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),ns)
History=ns['MappingHistory']
def fixture(mapping):
 m=dict(time=0.,inside=[[j==mapping[i] for j in range(4)] for i in range(4)],released=[True]*4,closed=[False]*4,on_board=[False]*4)
 e=SimpleNamespace(history=History([0,1,2,3]),mapping=np.arange(4),parts=list(range(4)),evaluation_scoring_profile='supported_placement_v2',_observables={})
 e.measurements=lambda:m
 def post(action):m['time']+=1;e.history.update(m)
 e._post_action=post;apply(e);return e,m
class FreeChoiceTests(unittest.TestCase):
 def test_all_assignments_and_legal_orders(self):
  for mapping in itertools.permutations(range(4)):
   for bottom in [0,1]:
    for filling in [2,3]:
     e,m=fixture(mapping);e._post_action(None)
     self.assertEqual(e.history.phase,'conceal');self.assertEqual(e.history.mapping,list(mapping))
     m['closed']=[True]*4;e._post_action(None);self.assertEqual(e.history.phase,'assemble')
     for i in [bottom,filling,5-filling,1-bottom]:
      m['closed'][mapping[i]]=False;e._post_action(None)
      m['inside'][i]=[False]*4;m['on_board'][i]=True;e._post_action(None)
      m['closed'][mapping[i]]=True;e._post_action(None)
     self.assertEqual(e.history.phase,'complete');self.assertEqual(e.history.violations,[])
 def test_duplicates_missing_and_grasped_do_not_freeze(self):
  for mapping in [(0,0,2,3),(1,1,1,1)]:
   e,m=fixture(mapping);e._post_action(None);self.assertEqual(e.history.phase,'pack')
  for field in ['missing','grasped','ambiguous']:
   e,m=fixture((3,2,1,0))
   if field=='missing':m['inside'][0]=[False]*4
   elif field=='grasped':m['released'][2]=False
   else:m['inside'][0][0]=True
   self.assertIsNone(chosen_mapping(m));e._post_action(None);self.assertEqual(e.history.phase,'pack')
 def test_wrong_first_drawer_and_search_stay_failures(self):
  for wrong in [True,False]:
   e,m=fixture((3,2,1,0));e._post_action(None);m['closed']=[True]*4;e._post_action(None)
   m['closed'][1 if wrong else 3]=False;e._post_action(None)
   if not wrong:m['closed'][2]=False;e._post_action(None)
   self.assertIn('wrong_first_drawer' if wrong else 'searching_multiple_drawers',e.history.violations)
 def test_order_and_multiple_placement_stay_failures(self):
  for items in [[2],[0,1]]:
   e,m=fixture((0,1,2,3));e._post_action(None);m['closed']=[True]*4;e._post_action(None)
   m['closed'][0]=False;e._post_action(None)
   for i in items:m['on_board'][i]=True
   e._post_action(None)
   self.assertIn('invalid_stack_order' if items==[2] else 'multiple_ingredients_placed_together',e.history.violations)
 def test_repacking_before_concealment_and_frozen_retrieval(self):
  e,m=fixture((0,1,2,3));e._post_action(None)
  m['inside']=[[j==3-i for j in range(4)] for i in range(4)]
  e._post_action(None);self.assertEqual(e.history.phase,'pack');e._post_action(None)
  self.assertEqual(e.history.mapping,[3,2,1,0])
  m['closed']=[True]*4;e._post_action(None)
  m['inside']=[[j==i for j in range(4)] for i in range(4)];e._post_action(None)
  self.assertEqual(e.history.mapping,[3,2,1,0])
 def test_instruction_cannot_disclose_mapping(self):
  texts={}
  for mapping in itertools.permutations(range(4)):
   e,m=fixture(mapping);e._post_action(None)
   for phase in ['pack','conceal','assemble','complete']:
    e.history.phase=phase;texts.setdefault(phase,set()).add(e.instruction())
  self.assertTrue(all(len(values)==1 for values in texts.values()))
 def test_invalid_profile_rejected(self):
  with self.assertRaises(ValueError):apply(SimpleNamespace(evaluation_scoring_profile='original'))
if __name__=='__main__':unittest.main()
