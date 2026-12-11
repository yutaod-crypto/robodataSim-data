"""Allocation component metrics; full-task assembly scoring remains separate."""
import numpy as np
TOTAL_SAUCE_ML=12.
RELATIVE_TOLERANCE=.20

def targets(bread_areas):
 area=np.asarray(bread_areas,float)
 if len(area)!=2 or np.any(area<=0):raise ValueError('Two positive bread areas required')
 shares=area/area.sum()
 return dict(shares=shares.tolist(),sauce_ml=(TOTAL_SAUCE_ML*shares).tolist())

def allocation_metrics(bread_areas,meat_mass,vegetable_mass,sauce_ml,initial_meat,initial_vegetable):
 t=targets(bread_areas);checks={};measurements={}
 for name,actual,total in [('meat',meat_mass,initial_meat),('vegetable',vegetable_mass,initial_vegetable),('sauce',sauce_ml,TOTAL_SAUCE_ML)]:
  expected=np.array(t['shares'])*total;actual=np.asarray(actual,float)
  error=abs(actual-expected)/expected
  checks[name]=bool(np.all(np.isfinite(actual)) and np.all(error<=RELATIVE_TOLERANCE+1e-9))
  measurements[name]=dict(actual=actual.tolist(),target=expected.tolist(),relative_error=error.tolist())
 return dict(allocation_pass=all(checks.values()),checks=checks,measurements=measurements,scope='Allocation component only; does not establish cutting, physical support, release or full task success.')

class SauceInventory:
 def __init__(self,stock_ml,breads):
  self.initial=float(stock_ml);self.remaining=float(stock_ml);self.on_bread={n:0. for n in breads};self.spilled=0.
 def dispense(self,ml,bread=None):
  if not np.isfinite(ml) or ml<0:raise ValueError('Dispense volume must be finite and nonnegative')
  amount=min(float(ml),self.remaining);self.remaining-=amount
  if bread in self.on_bread:self.on_bread[bread]+=amount
  else:self.spilled+=amount
  return amount
 def status(self):
  error=self.initial-self.remaining-sum(self.on_bread.values())-self.spilled
  return dict(initial_ml=self.initial,remaining_ml=self.remaining,on_bread_ml=self.on_bread.copy(),spill_ml=self.spilled,conservation_error_ml=error,inventory_pass=abs(error)<1e-8 and self.remaining>=-1e-9 and self.spilled<=.6)
