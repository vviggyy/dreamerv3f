"""
Trajectory recording evaluation script for interpretability analysis.
Records agent positions and world model activations during evaluation.

Usage:
  python dreamerv3/main.py \
    --configs crafter_small size1m \
    --logdir ./logdir/crafter_run1 \
    --script eval_trajectory \
    --eval_trajectory.num_episodes 5 \
    --eval_trajectory.save_path ./trajectories \
    --jax.platform cpu

  # Checkpoint is auto-detected from logdir/ckpt/latest.
  # Override with --run.from_checkpoint TIMESTAMP_DIR if needed.
"""

from collections import defaultdict
from functools import partial as bind
import pickle
import signal
import sys

import elements
import embodied
import numpy as np


def eval_trajectory(make_agent, make_env, make_logger, args):
  agent = make_agent()
  logger = make_logger()

  logdir = elements.Path(args.logdir)
  logdir.mkdir()
  print('Logdir', logdir)

  # Trajectory storage
  et_config = args.eval_trajectory

  # Resolve checkpoint: explicit path or auto-detect latest from logdir
  load_checkpoint = et_config.load_checkpoint
  from_checkpoint = args.from_checkpoint
  if load_checkpoint:
    if not from_checkpoint:
      latest_file = logdir / 'ckpt' / 'latest'
      assert latest_file.exists(), (
          f"No --run.from_checkpoint given and no ckpt/latest found in {logdir}. "
          f"Set --eval_trajectory.load_checkpoint False for untrained agent.")
      latest_name = latest_file.read_text().strip()
      from_checkpoint = str(logdir / 'ckpt' / latest_name)
      print(f'Auto-detected checkpoint: {from_checkpoint}')
  else:
    from_checkpoint = None
    print('Using UNTRAINED (random) weights')

  save_path = elements.Path(et_config.save_path or str(logdir / 'trajectories'))
  save_path.mkdir()
  num_episodes = et_config.num_episodes
  save_combined = bool(getattr(et_config, 'save_combined', False))

  print(f'Will record {num_episodes} episodes to {save_path}')

  # Storage for current episode
  episode_data = defaultdict(list)
  completed_episodes = []
  episode_count = [0]  # Use list for mutability in closure
  prev_achievements = {}  # Track previous achievement counts to detect new unlocks

  def logfn(tran, worker): #OBSERVER
    if worker != 0:
      return

    # Start new episode
    if tran['is_first']:
      episode_data.clear()
      prev_achievements.clear()
      print(f"\n--- Episode {episode_count[0] + 1} started ---")

    # Record trajectory data
    episode_data['player_pos'].append(tran['player_pos'].copy())
    episode_data['reward'].append(float(tran['reward']))
    episode_data['action'].append(tran.get('action', 0))
    # image is ~12KB/step and vital_dynamics never uses it (its world map is
    # reconstructed from the env seed, not the recorded frame). Skip it in
    # vitals_only mode so long more-cows episodes don't blow up RAM/disk.
    if not et_config.vitals_only:
      episode_data['image'].append(tran['image'].copy())
    if 'log/player_facing_x' in tran:
      facing = np.array([tran['log/player_facing_x'], tran['log/player_facing_y']], dtype=np.int32)
      episode_data['player_facing'].append(facing)

    # Record interoceptive vitals (health/food/drink/energy) per step, if logged
    for vital in ('health', 'food', 'drink', 'energy'):
      key = f'log/{vital}'
      if key in tran:
        episode_data[f'vital_{vital}'].append(int(tran[key]))

    # Record cow counters per step, if logged (crafter wrapper emits these).
    # num_cows_worldgen is constant across the episode (initial supply); world/
    # inview track the live total + the subset the agent can actually see. Tiny
    # ints, so recorded even in vitals_only mode.
    for cow_key in ('num_cows_worldgen', 'num_cows_world', 'num_cows_inview'):
      key = f'log/{cow_key}'
      if key in tran:
        episode_data[cow_key].append(int(tran[key]))

    # Record the day/night cycle per step, if logged (crafter wrapper emits
    # log/daylight in [0,1], 1=noon ~0=midnight, and log/env_step = crafter's
    # internal step counter). Tiny scalars; used by vital_dynamics to shade the
    # per-episode timeline by day/night. env_step lets daylight be recomputed
    # from crafter's formula for pkls that predate daylight logging.
    if 'log/daylight' in tran:
      episode_data['daylight'].append(float(tran['log/daylight']))
    if 'log/env_step' in tran:
      episode_data['env_step'].append(int(tran['log/env_step']))

    # Track achievements and print when new ones are unlocked
    current_achievements = {}
    for key in tran:
      if key.startswith('log/achievement_'):
        achievement_name = key[len('log/achievement_'):]
        count = int(tran[key])
        current_achievements[achievement_name] = count
        # Check if this is a new unlock (count increased)
        prev_count = prev_achievements.get(achievement_name, 0)
        if count > prev_count:
          step = len(episode_data['player_pos'])
          print(f"  Step {step}: {achievement_name} (+{count - prev_count}, total: {count})")
    prev_achievements.update(current_achievements)

    # Store final achievement counts for this step
    if current_achievements:
      episode_data['achievements'].append(current_achievements.copy())

    # Record world model activations if available (legacy replay_context path).
    # Skipped when record_activations=False (e.g. vitals/achievement-only runs):
    # deter/stoch are ~12KB/step each, so dropping them roughly halves what's
    # left after the per-layer act/* arrays are off — matters for disk AND for
    # the RAM used when vital_dynamics loads every episode at once.
    if et_config.record_activations and not et_config.vitals_only:
      if 'dyn/deter' in tran:
        episode_data['deter'].append(tran['dyn/deter'].copy())
      if 'dyn/stoch' in tran:
        episode_data['stoch'].append(tran['dyn/stoch'].copy())

    # Record per-layer activations (record_activations=True path). In
    # light_activations mode keep ONLY dyn/deter+dyn/stoch and drop the heavy
    # enc/pol/val layers (enc/cnn* is ~88% of the trajectory) so deter-based
    # spatial analyses can run on long episodes that would otherwise OOM.
    light = getattr(et_config, 'light_activations', False)
    for key in tran:
      if key.startswith('activations/'):
        layer_name = key[len('activations/'):]  # e.g. 'enc/cnn0' or 'dyn/deter'
        if light and not layer_name.startswith('dyn/'):
          continue
        store_key = f'act/{layer_name}'
        episode_data[store_key].append(tran[key].copy())

    # End of episode
    if tran['is_last']:
      episode_count[0] += 1
      ep_num = episode_count[0]

      # Convert lists to arrays (except achievements which stays as list of dicts)
      ep_result = {}
      for k, v in episode_data.items():
        if k == 'achievements':
          ep_result[k] = v  # Keep as list of dicts
        else:
          ep_result[k] = np.array(v)
      ep_result['episode'] = ep_num
      ep_result['length'] = len(episode_data['player_pos'])
      ep_result['total_reward'] = sum(episode_data['reward'])
      ep_result['layer_names'] = sorted(
          k[len('act/'):] for k in ep_result if k.startswith('act/'))
      ep_result['final_achievements'] = current_achievements.copy()

      # Summarize achievements for this episode
      unlocked = {k: v for k, v in current_achievements.items() if v > 0}
      print(f"Episode {ep_num} finished: length={ep_result['length']}, "
            f"reward={ep_result['total_reward']:.1f}")
      if unlocked:
        print(f"  Achievements: {unlocked}")
      else:
        print(f"  Achievements: none")

      # Keep the full episode (activations/images) in RAM only when the combined
      # all_episodes.pkl is requested. Otherwise each episode is already on disk
      # as episode_NNN.pkl, so retain just a light summary: holding every full
      # episode made peak RSS scale with the whole eval set and OOM'd long-episode
      # runs (e.g. ~89 GB of eval data > 100 GB job limit).
      if save_combined:
        completed_episodes.append(ep_result)
      else:
        light = {k: ep_result[k] for k in (
            'episode', 'length', 'total_reward', 'final_achievements',
            'layer_names')}
        light['_shapes'] = {
            k: tuple(ep_result[k].shape[1:]) for k in ep_result
            if (k.startswith('act/') or k in ('deter', 'stoch'))
            and hasattr(ep_result[k], 'shape')}
        completed_episodes.append(light)

      # Save intermediate results
      if ep_num <= num_episodes:
        ep_file = save_path / f'episode_{ep_num:03d}.pkl'
        with open(str(ep_file), 'wb') as f:
          pickle.dump(ep_result, f)
        print(f"  Saved to {ep_file}")

  # Create environment with fixed_seed so all episodes use the same world
  # Pass random_spawn through from config if set
  env_overrides = dict(fixed_seed=True)
  island_meta = None
  fixed_layout_meta = False
  if hasattr(args, 'env') and hasattr(args.env, 'crafter'):
    rs = getattr(args.env.crafter, 'random_spawn', False)
    if rs:
      env_overrides['random_spawn'] = True
    # Record fixed_layout (if used) so plot backgrounds/masks rebuild the true
    # terrain shell — stock worldgen puts water in the wrong tiles otherwise.
    if getattr(args.env.crafter, 'fixed_layout', False):
      fixed_layout_meta = True
      env_overrides['fixed_layout'] = True
    # Record island-border params (if used) so plot backgrounds render the blob.
    if getattr(args.env.crafter, 'island_border', False):
      island_meta = {
          'fill': float(getattr(args.env.crafter, 'island_fill', 0.72)),
          'roughness': float(getattr(args.env.crafter, 'island_roughness', 0.16)),
          'seed': int(getattr(args.env.crafter, 'island_seed', -1)),
      }
  env = make_env(0, **env_overrides)
  try:
    env_seed = env._seed
  except (AttributeError, ValueError):
    env_seed = None
  try:
    area = tuple(env._env._world._mat_map.shape)
  except (AttributeError, ValueError):
    area = None
  # Compute the actual world seed that crafter uses internally:
  # crafter.Env.reset() derives seed as hash((self._seed, self._episode))
  # With fixed_seed=True, _episode is always reset to 0 before reset(),
  # so the world seed is hash((env_seed, 1)) since reset increments first.
  if env_seed is not None:
    world_seed = hash((env_seed, 1))
  else:
    world_seed = None
  fns = [bind(make_env, i, **env_overrides) for i in range(1)]  # Single env for trajectory recording
  driver = embodied.Driver(fns, parallel=False) #CONTROLLER
  driver.on_step(logfn) #logfn is a callback

  # Load checkpoint — use regex to skip opt/ state so mismatched optimizer
  # configs (e.g. different wd setting) don't cause a shape mismatch error.
  if from_checkpoint:
    import pathlib as _pl
    _ckpt_file = _pl.Path(from_checkpoint) / 'agent.pkl'
    with open(_ckpt_file, 'rb') as _f:
      _ckpt_data = pickle.load(_f)
    agent.load(_ckpt_data, regex=r'^(?!opt/)')

  def _save_results(tag=''):
    """Save all completed episodes to disk. Called on success, crash, or signal."""
    if not completed_episodes:
      print(f"WARNING: No completed episodes to save{tag}.")
      return

    # Validate episodes before saving
    valid_episodes = []
    for i, ep in enumerate(completed_episodes):
      if not ep.get('length'):  # length == len(player_pos)
        print(f"WARNING: Episode {ep.get('episode', i)} has empty player_pos, skipping.")
        continue
      valid_episodes.append(ep)

    if not valid_episodes:
      print(f"WARNING: All {len(completed_episodes)} episodes had empty player_pos, nothing to save.")
      return

    all_file = save_path / 'all_episodes.pkl'
    save_data = {
        'episodes': valid_episodes,
        'env_seed': env_seed,
        'world_seed': world_seed,
        'fixed_seed': True,
        'task': 'crafter',
        'area': area,
        'island': island_meta,   # None unless island_border was used
        'fixed_layout': fixed_layout_meta,   # False unless fixed_layout was used
    }
    # all_episodes.pkl is a verbatim concat of the per-episode episode_*.pkl files
    # (carries all activations/images -> tens of GB) and every downstream loader
    # prefers episode_*.pkl, falling back to this only when the per-episode files
    # are absent. It is therefore redundant storage + an OOM risk, so it is written
    # only when explicitly requested (eval_trajectory.save_combined=True). The
    # lightweight metadata sidecar below is ALWAYS written.
    if save_combined:
      with open(str(all_file), 'wb') as f:
        pickle.dump(save_data, f)
      print(f"\nSaved {len(valid_episodes)} episodes to {all_file}{tag}")
    else:
      print(f"\nSaved {len(valid_episodes)} per-episode pkls to {save_path}{tag} "
            f"(all_episodes.pkl skipped; set eval_trajectory.save_combined=True to write it)")

    # Lightweight metadata sidecar — all_episodes.pkl can be tens of GB (it
    # carries activations), so downstream tools that only need the world
    # metadata (e.g. tuning_curve's population-map world panel) read this
    # instead of loading the whole pickle.
    try:
      import json
      meta_file = save_path / 'trajectory_meta.json'
      meta_only = {k: v for k, v in save_data.items() if k != 'episodes'}
      with open(str(meta_file), 'w') as f:
        json.dump(meta_only, f)
    except Exception as e:
      print(f"  (could not write trajectory_meta.json: {e})")

  # Signal handler for SIGTERM (SLURM sends this before killing)
  def _sigterm_handler(signum, _frame):
    print(f"\nReceived signal {signum}, saving partial results...")
    _save_results(tag=' (partial, interrupted by signal)')
    sys.exit(1)

  signal.signal(signal.SIGTERM, _sigterm_handler)

  print('Start trajectory recording')
  policy = lambda *args: agent.policy(*args, mode='eval')
  driver.reset(agent.init_policy)

  # Run until we have enough episodes, with crash resilience
  try:
    while episode_count[0] < num_episodes:
      driver(policy, steps=100)
      print(f"  Progress: {episode_count[0]}/{num_episodes} episodes completed",
            end='\r', flush=True)
    print()  # newline after progress
  except Exception as e:
    print(f"\nERROR during recording: {e}")
    _save_results(tag=' (partial, crashed)')
    raise

  # Save final results
  _save_results()

  if env_seed is not None:
    print(f"Environment seed: {env_seed}")
    print(f"World seed (all episodes): {world_seed}")

  # Print summary
  print("\n=== Trajectory Recording Summary ===")
  print(f"Episodes recorded: {len(completed_episodes)}")
  lengths = [ep['length'] for ep in completed_episodes]
  rewards = [ep['total_reward'] for ep in completed_episodes]
  print(f"Avg length: {np.mean(lengths):.1f} +/- {np.std(lengths):.1f}")
  print(f"Avg reward: {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")

  # Aggregate achievement stats
  if completed_episodes and 'final_achievements' in completed_episodes[0]:
    print("\n=== Achievement Summary ===")
    all_achievements = defaultdict(list)
    for ep in completed_episodes:
      for k, v in ep.get('final_achievements', {}).items():
        all_achievements[k].append(v)

    # Sort by average count (most common first)
    sorted_achievements = sorted(
        all_achievements.items(),
        key=lambda x: np.mean(x[1]),
        reverse=True
    )

    # Print achievements that were unlocked at least once
    unlocked_any = [(k, v) for k, v in sorted_achievements if sum(v) > 0]
    never_unlocked = [k for k, v in sorted_achievements if sum(v) == 0]

    if unlocked_any:
      print("Achieved (avg count across episodes):")
      for name, counts in unlocked_any:
        avg = np.mean(counts)
        times_unlocked = sum(1 for c in counts if c > 0)
        print(f"  {name}: {avg:.1f} avg ({times_unlocked}/{len(counts)} episodes)")

    if never_unlocked:
      print(f"\nNever achieved: {', '.join(never_unlocked)}")

  # Write achievement summary to file in logdir root
  if completed_episodes and 'final_achievements' in completed_episodes[0]:
    summary_file = logdir / 'eval_achievements.out'
    lines = []
    lines.append(f"Eval Trajectory Achievement Summary ({len(completed_episodes)} episodes)")
    lines.append(f"Avg length: {np.mean(lengths):.1f} +/- {np.std(lengths):.1f}")
    lines.append(f"Avg reward: {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")
    lines.append("")

    # Per-episode breakdown
    for ep in completed_episodes:
      unlocked = {k: v for k, v in ep.get('final_achievements', {}).items() if v > 0}
      lines.append(f"Episode {ep['episode']}: reward={ep['total_reward']:.1f}, "
                    f"length={ep['length']}, achievements={unlocked or 'none'}")

    lines.append("")
    lines.append("--- Aggregate ---")
    for name, counts in sorted_achievements:
      avg = np.mean(counts)
      times_unlocked = sum(1 for c in counts if c > 0)
      lines.append(f"  {name}: {avg:.1f} avg ({times_unlocked}/{len(counts)} episodes)")

    summary_file.write('\n'.join(lines))
    print(f"\nAchievement summary saved to {summary_file}")

  if completed_episodes:
    ep0 = completed_episodes[0]
    shapes = ep0.get('_shapes') or {
        k: tuple(v.shape[1:]) for k, v in ep0.items()
        if (k.startswith('act/') or k in ('deter', 'stoch'))
        and hasattr(v, 'shape')}
    if ep0.get('layer_names'):
      print(f"\nPer-layer activations recorded: {ep0['layer_names']}")
      for ln in ep0['layer_names']:
        print(f"  act/{ln}: {shapes.get(f'act/{ln}')}")
    elif 'deter' in shapes:
      print(f"\nDeter shape per step: {shapes['deter']}")
      print(f"Stoch shape per step: {shapes.get('stoch')}")
    else:
      print("\nNote: World model activations not recorded (enable replay_context)")

  logger.close()
