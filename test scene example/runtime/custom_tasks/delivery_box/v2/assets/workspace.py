"""Proposed spread-out pickup region; reach evidence is pose- and revision-specific."""
# World metres. Former measured region: X[-.34,-.10], Y[-.38,-.28].
XY=(-.34,0.,-.40,-.16)
Z=(.815,1.12)
CLOSING_YAW_DEG=(67.5,112.5)
BOX_XY=(-.20,.04)
PROP_GAP=.08

def contains(point,margin=0.):
    x,y=point[:2];return XY[0]+margin<=x<=XY[1]-margin and XY[2]+margin<=y<=XY[3]-margin
