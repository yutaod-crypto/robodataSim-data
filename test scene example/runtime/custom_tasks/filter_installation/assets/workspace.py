"""Separated initial work areas; support follows the prefilter across assignments."""
import itertools
import numpy as np
SLOTS=np.array([[-.20,-.24],[-.40,-.02],[-.39,.27]])
JITTER=np.array([.022,.025])
PART_RADIUS=.072
MIN_GAP=.05
HOUSING_YAW_RANGE=np.deg2rad([60.,90.])

def sample_layout(rng):
 for _ in range(500):
  points=SLOTS+rng.uniform(-JITTER,JITTER,(3,2))
  if any(np.linalg.norm(points[i]-points[j])<2*PART_RADIUS+MIN_GAP for i,j in itertools.combinations(range(3),2)):continue
  housing=np.array([-.15,.12])+rng.uniform(-.012,.012,2)
  if any(np.linalg.norm(p-housing)<.118+PART_RADIUS+.035 for p in points):continue
  yaw=float(rng.uniform(*HOUSING_YAW_RANGE))
  rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
  # Conservative world bounds of the rotated housing/open-lid work envelope.
  corners=np.array([[-.13,-.105],[-.13,.105],[.28,-.105],[.28,.105]])@rotation.T+housing
  low=corners.min(axis=0);high=corners.max(axis=0)
  if any(np.linalg.norm(np.maximum(0,np.maximum(low-(p+PART_RADIUS),(p-PART_RADIUS)-high)))<.025 for p in points):continue
  # Lid opens toward +Y, to the side of the robot.
  assignment=rng.permutation(3)
  return dict(housing_xy=housing,housing_yaw=yaw,
              parts={name:dict(xy=points[assignment[i]],yaw=float(rng.uniform(-np.pi,np.pi)),slot=int(assignment[i])) for i,name in enumerate(('cartridge','prefilter','collar'))})
 raise RuntimeError('Could not find a separated reset layout')
