# sim-to-real-rl

Real-world deployment and evaluation code for [Phys2Real](https://arxiv.org/abs/2510.11689) (ICRA 2026).

See the [phys2real](https://github.com/phys2real/phys2real) top-level repo for full setup instructions and project overview.

## Structure

- `real_env.py` — Gym-style interface wrapping xArm robot, RealSense cameras, and ArUco tracking
- `play_real.py` — Loads trained RL policies and runs them on hardware
- `vlm/` — VLM queries for physics parameter priors during deployment
- `analysis/` — Scripts for generating paper figures
- `visualization/` — Trajectory visualization

## Usage

```bash
python play_real.py --config rl_games_ppo_cfg_rma.yaml
```

Configuration files: `rl_games_ppo_cfg_rma.yaml`, `rl_games_ppo_cfg_tblock.yaml`, `rl_games_ppo_cfg_hammer.yaml`

## Note

Several scripts contain hardcoded paths. Search for `/home/` to find paths that need updating for your setup.

## License

MIT — see [LICENSE](LICENSE).
