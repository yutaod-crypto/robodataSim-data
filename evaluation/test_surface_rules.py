"""Safety of native predicate replacement, preserved rules and current descriptions."""
import ast
import json
from pathlib import Path
from types import MethodType
import unittest
import numpy as np
from evaluation.surface_placement_v3 import rewrite, INSTRUCTIONS
from evaluation import configure

class SourceFixture:
    def decision(self):
        return self.ready and self.pose > .9 and not self.failed
    def repeated(self):
        return self.pose > .9 or self.pose > .9

class SurfaceRulesTests(unittest.TestCase):
    def test_rewrite_preserves_surrounding_conditions(self):
        e=SourceFixture();e.pose=0;e.ready=True;e.failed=False
        patched=rewrite(e.decision,'self.pose > .9','True')
        self.assertTrue(patched());self.assertFalse(e.decision())
        e.failed=True;self.assertFalse(patched())
        e.failed=False;e.ready=False;self.assertFalse(patched())
    def test_changed_or_duplicated_native_source_refused(self):
        e=SourceFixture()
        with self.assertRaises(RuntimeError):rewrite(e.decision,'self.pose > .8','True')
        with self.assertRaises(RuntimeError):rewrite(e.repeated,'self.pose > .9','True')
    def test_pizza_changes_brush_only(self):
        root=Path(__file__).resolve().parents[1]
        source=root/'test scene example/runtime/custom_tasks/_snapshots/sacda02057b75465649f7/envs/scene.py'
        tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef));fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='status')
        # Compile only the native status method, keeping real native predicate logic.
        ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
        # inspect needs the actual original source lines.
        ns['status'].__code__=ns['status'].__code__.replace(co_firstlineno=fn.lineno)
        class E:pass
        e=E();e.rot={'brush':0.,'sauce':1.,'cheese':1.};e.held=set();e.geoms={n:{i+1} for i,n in enumerate(e.rot)}
        from types import SimpleNamespace as S
        contacts=[S(dist=0,geom1=i+1,geom2=0) for i in range(3)]
        e.sim=S(model=S(geom_name2id=lambda n:0),data=S(contact=contacts,ncon=3))
        e.pose=lambda n:(None,np.diag([1.,1.,e.rot[n]]));e.released=lambda n:n not in e.held
        e.film=True;e.cheese_owner=True;e.geometry={'version':'fixture'}
        e.sauce_status=lambda:dict(success=True,physical_checks=True);e.cheese_status=e.sauce_status
        native=MethodType(ns['status'],e);revised=rewrite(native,'self.pose(n)[1][2,2]>.9',"n == 'brush' or self.pose(n)[1][2,2]>.9")
        self.assertFalse(native()['success']);self.assertTrue(revised()['success'])
        for name in ['sauce','cheese']:
            e.rot[name]=0.;self.assertFalse(revised()['success']);e.rot[name]=1.
        e.held={'brush'};self.assertFalse(revised()['success']);e.held=set()
        e.sim.data.contact=contacts[1:];e.sim.data.ncon=2;self.assertFalse(revised()['success'])
    def test_current_instructions_and_defaults_agree(self):
        root=Path(__file__).resolve().parents[1]
        for rel in ['evaluation/amp/runner/instructions.json','test scene example/runtime/horizonlogic_eval/instructions.json']:
            data=json.loads((root/rel).read_text())
            for task,text in INSTRUCTIONS.items():self.assertEqual(data[task],text)
        for task,text in INSTRUCTIONS.items():
            desc=json.loads((root/'evaluation/amp/descriptions'/f'{task}.json').read_text())
            self.assertEqual(desc['scene']+' '+desc['objective_and_rules'],text)
    def test_wrong_task_refused(self):
        from types import SimpleNamespace
        with self.assertRaises(ValueError):configure(SimpleNamespace(),'dishwasher',profile='surface_placement_v3')

if __name__=='__main__':unittest.main()
