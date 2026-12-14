"""Expand a sparse Git checkout to published scene/state inputs, without training videos."""
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]
m=json.loads((root/'splits/horizonlogic_20261203/single_arm_initial_states/manifest.json').read_text())
paths=sorted({str(Path(p).parent) for r in m['episodes'] for p in r['files'].values()})
subprocess.run(['git','-C',str(root),'sparse-checkout','add','--stdin'],input='\n'.join(paths)+'\n',text=True,check=True)
print('Selected published input directories:',len(paths))
