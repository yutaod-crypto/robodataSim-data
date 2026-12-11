"""Versioned, unit-independent allocation score. No simulator mutations."""
import itertools
import numpy as np
VERSION='proportional-allocation-v1'

def allocation(actual, targets, quantity_tolerance=.25, share_tolerance=.08):
    """Score 0–100; ratio alone cannot reward an empty or underfilled allocation.

    Pass: each recipient is within its target quantity band AND the largest share
    error is <= share_tolerance (absolute fraction, not relative percent).
    Score: mean quantity fidelity times share fidelity; exact targets give 100.
    Hard physical validity belongs to the caller, independently of this score.
    """
    keys=list(targets);t=np.array([targets[k] for k in keys],float);a=np.array([actual[k] for k in keys],float)
    if len(keys)<2 or not np.isfinite(t).all() or np.any(t<=0):raise ValueError('Positive finite targets for at least two recipients required')
    ideal=t/t.sum();valid=bool(np.isfinite(a).all() and np.all(a>=0))
    if not valid or a.sum()<=1e-12:
        return dict(version=VERSION,success=False,score=0.,ideal_shares=dict(zip(keys,ideal.tolist())),actual_shares=None,max_share_error=None,quantity_tolerance=quantity_tolerance,share_tolerance=share_tolerance,valid_amounts=valid)
    shares=a/a.sum();delta=np.abs(shares-ideal);relative=np.abs(a-t)/t
    ratio_quality=max(0.,1.-float(delta.sum()/2)/(1-float(ideal.min())))
    quantity_quality=float(np.mean(np.clip(1-relative,0,1)))
    return dict(version=VERSION,success=bool(np.all(relative<=quantity_tolerance+1e-10) and delta.max()<=share_tolerance+1e-10),score=100*ratio_quality*quantity_quality,ideal_shares=dict(zip(keys,ideal.tolist())),actual_shares=dict(zip(keys,shares.tolist())),max_share_error=float(delta.max()),relative_quantity_error=dict(zip(keys,relative.tolist())),quantity_tolerance=quantity_tolerance,share_tolerance=share_tolerance,valid_amounts=True)

def integer_targets(weights,total):
    """Largest-remainder quota; used by the expert only, not an exact-slot rule."""
    keys=list(weights);ideal=np.array([weights[k] for k in keys],float);ideal=ideal/ideal.sum()*total
    result=np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal-result),kind='stable')[:total-result.sum()]:result[i]+=1
    return dict(zip(keys,result.tolist()))

def discrete_allocation(actual, weights, total):
    """Whole pieces: accept all equally best integer splits, including ties.

    Missing / unsupported pieces fail. Quantization loss is removed from score so
    the closest achievable split gets 100 rather than demanding fractional flowers.
    """
    keys=list(weights);w=np.array([weights[k] for k in keys],float);w=w/w.sum()
    a=np.array([actual[k] for k in keys],float)
    possibilities=[np.array(x) for x in itertools.product(range(total+1),repeat=len(keys)) if sum(x)==total]
    best=min(float(np.abs(x/total-w).sum()/2) for x in possibilities)
    valid=bool(np.isfinite(a).all() and np.all(a>=0) and np.all(a==np.round(a)))
    full=valid and int(a.sum())==total
    loss=float(np.abs(a/total-w).sum()/2) if valid else 1.
    score=100*max(0.,1.-max(0.,loss-best)/max(1e-9,1-w.min()-best))*min(1.,float(a.sum())/total) if valid else 0.
    return dict(version=VERSION,success=bool(full and loss<=best+1e-10),score=float(score),ideal_shares=dict(zip(keys,w.tolist())),nearest_integer_targets=integer_targets(weights,total),quantization_error=best,actual_error=loss,all_pieces_validly_placed=bool(full))
