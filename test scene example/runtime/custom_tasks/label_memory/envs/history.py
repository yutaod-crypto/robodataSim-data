"""History-dependent Task 11 metric; failures annotate, never halt simulation."""
import copy
class LabelHistory:
 def __init__(self,labels):
  self.labels=list(map(int,labels));self.phase='inspect';self.inspected=[False]*2;self.concealed=[False]*2;self.stacked=False;self.weighed=[False]*2;self.sorted=[False]*2;self.active=None;self.first_choice=[None]*2;self.violations=[];self.events=[]
 def event(self,name,t,**kw):self.events.append(dict(event=name,time=float(t),**kw))
 def violation(self,name,t):
  if name not in self.violations:self.violations.append(name);self.event('violation',t,reason=name)
 def update(self,m):
  t=m['time']
  for i in range(2):
   if m['visible'][i]:
    if self.concealed[i]:self.violation('reinspected_'+str(i),t)
    if not self.inspected[i]:self.inspected[i]=True;self.event('label_seen',t,package=i)
   if m['upright'][i] and m['released'][i] and not m['visible'][i] and not self.concealed[i]:
    if not all(self.inspected):self.violation('concealed_before_both_inspected',t)
    self.concealed[i]=True;self.event('label_concealed',t,package=i)
  if all(self.inspected) and self.phase=='inspect':self.phase='stack'
  if m['stacked'] and not self.stacked:
   if not all(self.inspected) or not all(self.concealed):self.violation('invalid_stack_prerequisites',t)
   self.stacked=True;self.phase='weigh';self.event('both_stacked',t)
  for i in range(2):
   if m['on_scale'][i] and not self.weighed[i]:
    if not self.stacked:self.violation('weighed_before_stack',t)
    if self.active is not None and self.active!=i:self.violation('weighed_before_previous_sorted',t)
    self.weighed[i]=True;self.active=i;self.phase='sort';self.event('weighed',t,package=i,mass_g=m['mass_g'])
   choices=[j for j,inside in enumerate(m['in_trays'][i]) if inside]
   if choices and self.first_choice[i] is None:
    j=choices[0];self.first_choice[i]=j
    if j!=self.labels[i]:self.violation('wrong_first_tray_'+str(i),t)
    if not self.weighed[i] or self.active!=i:self.violation('sorted_without_individual_weighing_'+str(i),t)
    self.sorted[i]=True;self.event('sorted',t,package=i,tray=j)
    if self.active==i:self.active=None
    self.phase='complete' if all(self.sorted) else 'weigh'
 def success(self,m):return self.phase=='complete' and not self.violations and all(m['in_trays'][i][self.labels[i]] for i in range(2)) and all(m['upright'])
 def export(self):return copy.deepcopy(self.__dict__)
 def restore(self,c):self.__dict__=copy.deepcopy(c)
