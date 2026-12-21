# Rebuild the selected backgrounds

Work in a copy of this complete folder, including `seed`, assets and helper scripts:

```bash
python build.py --source seed --out .
MUJOCO_GL=egl python render.py .
python verify.py .
MUJOCO_GL=egl python check_kitchen.py .
```

The builder automatically runs `apply_materials.py` and `apply_kitchen.py`; do not run them a second time on an already processed XML. Edit `appearance.json` and `kitchen_options.json` before rebuilding. See `PUBLICATION_VALIDATION.json` for the relocation, stability and rebuild checks. Exact XML-byte equality is reported separately from successful compilation.
