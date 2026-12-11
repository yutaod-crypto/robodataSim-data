"""Two cups share three finite ingredient stocks; scorer independent of solver."""
import copy
import numpy as np
from .scene import BobaTeaScene
from .flow import INGREDIENTS,add_streams,source_flow,receiver,update_streams

class BobaTeaAllocation(BobaTeaScene):
    def _load_model(self):
        super()._load_model();add_streams(self.model.worldbody)

    def _reset_internal(self):
        super()._reset_internal()
        self.spilled={k:0. for k in INGREDIENTS}
        self.liquid_started={n:False for n in self.cups}
        self.order_violations=[];self.events=[]
        self.retrieved={n:False for n in self.cups}

    def update_visuals(self):
        super().update_visuals()
        if hasattr(self,'supply'):update_streams(self)
        self.sim.forward()

    def transfer(self,dt):
        for ingredient in INGREDIENTS:
            mouth,velocity,rate=source_flow(self,ingredient)
            quantity=min(self.supply[ingredient],rate*dt)
            if quantity<=0:continue
            dest=receiver(self,mouth,velocity)
            accepted=min(quantity,max(0.,150-sum(self.cups[dest].values()))) if dest else 0.
            self.supply[ingredient]-=quantity;self.spilled[ingredient]+=quantity-accepted
            if dest:
                self.cups[dest][ingredient]+=accepted
                if not self.liquid_started[dest] and self.cups[dest]['milk']+self.cups[dest]['tea']>2.:
                    self.liquid_started[dest]=True
                    event=dict(cup=dest,time=float(self.sim.data.time),toppings_ml=self.cups[dest]['toppings'])
                    self.events.append(event)
                    if self.cups[dest]['toppings']<8.:self.order_violations.append(event)
        # Upright receiving/serving cups are the initial task contract. Tilting
        # causes proportional mixture loss, never silent retention or free refills.
        for name,parts in self.cups.items():
            _,r=self.pose(name)
            if r[2,2]<.7:
                total=sum(parts.values());loss=min(total,20*dt)
                for ingredient in INGREDIENTS:
                    amount=loss*parts[ingredient]/max(total,1e-12)
                    parts[ingredient]-=amount;self.spilled[ingredient]+=amount
            p,_=self.pose(name);basket=self.pose('basket')[0]
            if np.linalg.norm(p[:2]-basket[:2])>.14:self.retrieved[name]=True
        self.update_visuals()

    def _post_action(self,action):
        self.transfer(self.control_timestep)
        return super()._post_action(action)

    def measurements(self):
        cups={}
        for i,(name,parts) in enumerate(self.cups.items()):
            p,r=self.pose(name);mat=self.pose('mat'+str(i))[0]
            cups[name]=dict(ingredients_ml=parts.copy(),total_ml=sum(parts.values()),milk_fraction=parts['milk']/max(1e-9,parts['milk']+parts['tea']),
                upright=bool(r[2,2]>.96),on_mat=bool(np.linalg.norm(p[:2]-mat[:2])<.023 and abs(p[2]-mat[2]-.004)<.009),
                released=not self._check_grasp(self.robots[0].gripper,getattr(self,name).contact_geoms),retrieved=self.retrieved[name])
        balance={k:abs(self.cups['cup0'][k]-self.cups['cup1'][k])/max(1e-9,(self.cups['cup0'][k]+self.cups['cup1'][k])/2) for k in INGREDIENTS}
        totals=[sum(v.values()) for v in self.cups.values()]
        balance['total']=abs(totals[0]-totals[1])/max(1e-9,sum(totals)/2)
        conservation={k:abs(self.initial_supply[k]-self.supply[k]-self.spilled[k]-sum(p[k] for p in self.cups.values())) for k in INGREDIENTS}
        sources_parked=all(self.pose(k)[1][2,2]>.96 and abs(self.pose(k)[0][2]-self.table_offset[2])<.009 and not self._check_grasp(self.robots[0].gripper,getattr(self,k).contact_geoms) for k in INGREDIENTS)
        return dict(cups=cups,relative_difference=balance,conservation_error_ml=conservation,supply_ml=self.supply.copy(),spill_ml=self.spilled.copy(),sources_parked=bool(sources_parked),order_violations=self.order_violations)

    def _check_success(self):
        if not hasattr(self,'spilled'):return False
        m=self.measurements()
        return bool(all(c['retrieved'] and c['upright'] and c['on_mat'] and c['released'] and 97.5<=c['total_ml']<=127.5 and 8<=c['ingredients_ml']['toppings']<=12 and .35<=c['milk_fraction']<=.45 for c in m['cups'].values())
            and all(v<=.2 for v in m['relative_difference'].values()) and not self.order_violations and all(self.liquid_started.values())
            and m['sources_parked'] and sum(self.spilled.values())<=8 and all(self.spilled[k]<=.05*self.initial_supply[k] for k in INGREDIENTS)
            and all(v<1e-6 for v in m['conservation_error_ml'].values()) and all(v>=-1e-8 for v in self.supply.values()))

    def evaluator_status(self):return dict(success=self._check_success(),measurements=self.measurements())

    def export_episode_context(self):
        c=super().export_episode_context()
        c.update(copy.deepcopy(dict(spilled=self.spilled,liquid_started=self.liquid_started,order_violations=self.order_violations,events=self.events,retrieved=self.retrieved)))
        return c
