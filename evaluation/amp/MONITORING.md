# Durable execution and monitoring

The batch advances automatically through its selected cases. Use `tmux` or user systemd so closing a terminal does not kill it. For systemd, put **nonsecret** paths and the API key in a private local environment file (mode `600`), never in this repository. The supervisor itself stays outside the policy sandbox.

```bash
systemd-run --user --unit=horizon-amp-label \
  --property=EnvironmentFile=/absolute/private/run.env \
  --property=Restart=on-failure --property=RestartSec=60 \
  /absolute/path/to/agent/bin/python /absolute/repo/evaluation/amp/run.py \
  --config /absolute/private/config.json --episodes all --max-calls 150 \
  --output /absolute/results/label-api
journalctl --user -u horizon-amp-label -f
```

The environment file needs `HORIZON_SIM_PYTHON`, `HORIZON_SCRATCH`, `MUJOCO_GL=egl`, `PYNPUT_BACKEND=dummy`, and your chosen provider key. Login mode instead needs `HORIZON_CODEX_BIN` and your own logged-in account. Avoid secrets in command-line arguments.

`<output>/status.json` tracks the batch. `<output>/<task>_episode_NNN/status.json` updates while the agent runs. Simulator progress appears in `simulator_final.json` every 20 steps. Completed cases are accepted only after `validated_result.json` confirms replay.

A restarted supervisor skips completed cases but refuses to overwrite an incomplete attempt. Investigate and preserve it. Restarting the service does **not** restore a crashed Python policy kernel or authorize a fresh policy attempt. After an unrecoverable interruption, stop the service and use an explicitly labelled new output only if the protocol permits an infrastructure retry. This behavior intentionally makes ambiguous failures visible.
