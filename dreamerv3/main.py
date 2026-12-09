import importlib
import os
import pathlib
import sys
from functools import partial as bind

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

import elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml


def main(argv=None):
  from .agent import Agent
  [elements.print(line) for line in Agent.banner]

  configs = elements.Path(folder / 'configs.yaml').read()
  configs = yaml.YAML(typ='safe').load(configs)
  parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
  config = elements.Config(configs['defaults'])
  for name in parsed.configs:
    config = config.update(configs[name])
  config = elements.Flags(config).parse(other)

  # Inference / analysis scripts rebuild the agent from --configs and load a
  # trained checkpoint. If the rebuilt config differs from how the model was
  # trained, non-parameter settings (e.g. agent.dyn.rssm.gru_act) silently
  # mismatch: weights load fine but the forward pass uses the wrong nonlinearity
  # -> degenerate imagination. To prevent this, inherit BOTH the agent and env
  # blocks from the run's saved training config.yaml. CLI args still take
  # priority (re-applied below), so explicit overrides win.
  INFERENCE_SCRIPTS = (
      'eval_trajectory', 'eval_only', 'dream_decode', 'dream_vs_future',
      'dream_seed_ablation', 'replay_activations', 'inspect_replay',
      'state_probe')
  if config.script in INFERENCE_SCRIPTS and '{timestamp}' not in config.logdir:
    saved_path = elements.Path(config.logdir) / 'config.yaml'
    if saved_path.exists():
      saved = yaml.YAML(typ='safe').load(saved_path.read())
      inherit = {k: saved[k] for k in ('agent', 'env') if k in saved}
      if inherit:
        config = config.update(inherit)
        config = elements.Flags(config).parse(other)  # re-apply CLI overrides

  config = config.update(logdir=(
      config.logdir.format(timestamp=elements.timestamp())))

  if 'JOB_COMPLETION_INDEX' in os.environ:
    config = config.update(replica=int(os.environ['JOB_COMPLETION_INDEX']))
  print('Replica:', config.replica, '/', config.replicas)

  logdir = elements.Path(config.logdir)
  print('Logdir:', logdir)
  print('Run script:', config.script)
  if not config.script.endswith(('_env', '_replay')):
    logdir.mkdir()
    # Do NOT let inference/analysis scripts overwrite the training config.yaml —
    # that record is what those same scripts inherit from (above), and clobbering
    # it with a partial rebuilt config corrupts the training provenance.
    if config.script not in INFERENCE_SCRIPTS:
      config.save(logdir / 'config.yaml')

  def init():
    elements.timer.global_timer.enabled = config.logger.timer

  portal.setup(
      errfile=config.errfile and logdir / 'error',
      clientkw=dict(logging_color='cyan'),
      serverkw=dict(logging_color='cyan'),
      initfns=[init],
      ipv6=config.ipv6,
  )

  args = elements.Config(
      **config.run,
      replica=config.replica,
      replicas=config.replicas,
      seed=config.seed,
      logdir=config.logdir,
      scratch_dir=config.scratch_dir,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      report_length=config.report_length,
      consec_train=config.consec_train,
      consec_report=config.consec_report,
      replay_context=config.replay_context,
      eval_trajectory=config.eval_trajectory,
      dream_decode=config.dream_decode,
      dream_vs_future=config.dream_vs_future,
      dream_seed_ablation=config.dream_seed_ablation,
      replay_activations=config.replay_activations,
      inspect_replay=config.inspect_replay,
      state_probe=config.state_probe,
      env=config.env,  # so eval_trajectory can read args.env.crafter (fixed_layout/island metadata)
  )

  if config.script == 'train':
    embodied.run.train(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'train_eval':
    embodied.run.train_eval(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'eval_replay', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'eval_only':
    embodied.run.eval_only(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_logger, config),
        args)

  elif config.script == 'eval_trajectory':
    _rec_act = (config.eval_trajectory.record_activations
                and not config.eval_trajectory.vitals_only)
    config = config.update({'agent.record_activations': _rec_act})
    from . import eval_trajectory
    eval_trajectory.eval_trajectory(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_logger, config),
        args)

  elif config.script == 'dream_decode':
    config = config.update({
        'agent.report_dream_feats': True,
        'agent.report_openloop': False,  # discard the reconstruction video
    })
    from . import dream_decode
    dream_decode.dream_decode(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_replay, config, 'replay'),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'dream_vs_future':
    config = config.update({
        'agent.report_dream_feats': True,
        'agent.report_openloop': False,  # discard the reconstruction video
        'agent.dream_warmup': config.dream_vs_future.warmup,
        'agent.dream_horizon': config.dream_vs_future.horizon,
    })
    from . import dream_vs_future
    dream_vs_future.dream_vs_future(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_replay, config, 'replay'),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'dream_seed_ablation':
    config = config.update({
        'agent.report_seed_ablation': True,
        'agent.report_openloop': False,  # discard the reconstruction video
        'agent.seed_ablation_nseeds': config.dream_seed_ablation.n_seeds,
        'agent.seed_ablation_warmup_stride': config.dream_seed_ablation.warmup_stride,
        'agent.seed_ablation_noise_mode': config.dream_seed_ablation.noise_mode,
        'agent.seed_ablation_perturb_state': config.dream_seed_ablation.perturb_state,
        'agent.seed_ablation_perturb_state_mode': config.dream_seed_ablation.perturb_state_mode,
        'agent.seed_ablation_include_e': config.dream_seed_ablation.include_e,
        'agent.dream_warmup': config.dream_seed_ablation.warmup,
        'agent.dream_horizon': config.dream_seed_ablation.horizon,
    })
    from . import dream_seed_ablation
    dream_seed_ablation.dream_seed_ablation(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_replay, config, 'replay'),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'state_probe':
    config = config.update({'agent.probe_policy': True})
    from . import state_probe
    state_probe.state_probe(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_logger, config),
        args)

  elif config.script == 'replay_activations':
    config = config.update({'agent.record_activations': True})
    from . import replay_activations
    replay_activations.replay_activations(
        bind(make_agent, config),
        bind(make_logger, config),
        args)

  elif config.script == 'inspect_replay':
    config = config.update({'agent.report_dump_batch': True})
    from . import inspect_replay as _inspect_replay
    _inspect_replay.inspect_replay(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_replay, config, 'replay'),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel':
    embodied.run.parallel.combined(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel_env':
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_env(
        bind(make_env, config), config.replica, args, is_eval)

  elif config.script == 'parallel_envs':
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_envs(
        bind(make_env, config), bind(make_env, config), args)

  elif config.script == 'parallel_replay':
    embodied.run.parallel.parallel_replay(
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_stream, config),
        args)

  else:
    raise NotImplementedError(config.script)


def make_agent(config):
  from .agent import Agent
  from . import agent as agent_mod
  env = make_env(config, 0)
  notlog = lambda k: not k.startswith('log/')
  obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  env.close()
  if config.random_agent:
    return embodied.RandomAgent(obs_space, act_space)

  # Train-time A' (perturbed-vitals) replay scheme: render the crafter status-bar
  # pool Python-side and hand it to the agent BEFORE construction (report()/loss()
  # are traced eagerly, so a pool set afterward is invisible -- mirrors the
  # dream_seed_ablation driver). Only when training with train_scheme_mix A' > 0.
  agent_mod._APRIME_POOL = None
  aprime_w = dict(agent_mod._parse_scheme_mix(
      config.agent.train_scheme_mix)).get("A'", 0.0)
  if config.script in ('train', 'train_eval') and aprime_w > 0:
    from .dream_seed_ablation import _render_aprime_pool
    tmpenv = make_env(config, 0, fixed_seed=True)
    pool, _, pvitals = _render_aprime_pool(
        tmpenv, config.agent.train_scheme_perturb_vitals,
        int(config.agent.train_scheme_perturb_pool), config.seed)
    tmpenv.close()
    agent_mod._APRIME_POOL = pool
    print(f"[train_scheme_mix] A' bar pool: {pool.shape} over vitals {pvitals} "
          f"(A' weight={aprime_w})")

  cpdir = elements.Path(config.logdir)
  cpdir = cpdir.parent if config.replicas > 1 else cpdir
  return Agent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=config.logdir,
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=config.replica,
      replicas=config.replicas,
  ))


def make_logger(config):
  step = elements.Counter()
  logdir = config.logdir
  # Use scratch_dir for logs if set (preserving run name)
  if config.scratch_dir:
    run_name = elements.Path(config.logdir).name
    scratch_logdir = str(elements.Path(config.scratch_dir) / run_name)
  else:
    scratch_logdir = logdir
  multiplier = config.env.get(config.task.split('_')[0], {}).get('repeat', 1)
  outputs = []
  outputs.append(elements.logger.TerminalOutput(config.logger.filter, 'Agent'))
  for output in config.logger.outputs:
    if output == 'jsonl':
      outputs.append(elements.logger.JSONLOutput(scratch_logdir, 'metrics.jsonl'))
      outputs.append(elements.logger.JSONLOutput(
          scratch_logdir, 'scores.jsonl', 'episode/'))
    elif output == 'tensorboard':
      outputs.append(elements.logger.TensorBoardOutput(
          scratch_logdir, config.logger.fps))
    elif output == 'expa':
      exp = logdir.split('/')[-4]
      run = '/'.join(logdir.split('/')[-3:])
      proj = 'embodied' if logdir.startswith(('/cns/', 'gs://')) else 'debug'
      outputs.append(elements.logger.ExpaOutput(
          exp, run, proj, config.logger.user, config.flat))
    elif output == 'wandb':
      name = '/'.join(logdir.split('/')[-4:])
      outputs.append(elements.logger.WandBOutput(name))
    elif output == 'scope':
      outputs.append(elements.logger.ScopeOutput(elements.Path(scratch_logdir)))
    else:
      raise NotImplementedError(output)
  logger = elements.Logger(step, outputs, multiplier)
  return logger


def make_replay(config, folder, mode='train'):
  batlen = config.batch_length if mode == 'train' else config.report_length
  consec = config.consec_train if mode == 'train' else config.consec_report
  capacity = config.replay.size if mode == 'train' else config.replay.size / 10
  length = consec * batlen + config.replay_context
  assert config.batch_size * length <= capacity

  # Replay location: replay_dir (replay only) > scratch_dir (replay + logs) >
  # logdir. Both preserve the run name so different runs don't collide.
  if config.get('replay_dir', ''):
    run_name = elements.Path(config.logdir).name
    base_dir = elements.Path(config.replay_dir) / run_name
  elif config.scratch_dir:
    # Preserve run name from logdir so different runs don't collide
    run_name = elements.Path(config.logdir).name
    base_dir = elements.Path(config.scratch_dir) / run_name
  else:
    base_dir = elements.Path(config.logdir)
  directory = base_dir / folder
  if config.replicas > 1:
    directory /= f'{config.replica:05}'
  kwargs = dict(
      length=length, capacity=int(capacity), online=config.replay.online,
      chunksize=config.replay.chunksize, directory=directory)

  if config.replay.fracs.uniform < 1 and mode == 'train':
    assert config.jax.compute_dtype in ('bfloat16', 'float32'), (
        'Gradient scaling for low-precision training can produce invalid loss '
        'outputs that are incompatible with prioritized replay.')
    recency = 1.0 / np.arange(1, capacity + 1) ** config.replay.recexp
    selectors = embodied.replay.selectors
    kwargs['selector'] = selectors.Mixture(dict(
        uniform=selectors.Uniform(),
        priority=selectors.Prioritized(**config.replay.prio),
        recency=selectors.Recency(recency),
    ), config.replay.fracs)

  return embodied.replay.Replay(**kwargs)


def make_env(config, index, **overrides):
  suite, task = config.task.split('_', 1)
  if suite == 'memmaze':
    from embodied.envs import from_gym
    import memory_maze  # noqa
  ctor = {
      'dummy': 'embodied.envs.dummy:Dummy',
      'gym': 'embodied.envs.from_gym:FromGym',
      'dm': 'embodied.envs.from_dmenv:FromDM',
      'crafter': 'embodied.envs.crafter:Crafter',
      'dmc': 'embodied.envs.dmc:DMC',
      'atari': 'embodied.envs.atari:Atari',
      'atari100k': 'embodied.envs.atari:Atari',
      'dmlab': 'embodied.envs.dmlab:DMLab',
      'minecraft': 'embodied.envs.minecraft:Minecraft',
      'loconav': 'embodied.envs.loconav:LocoNav',
      'pinpad': 'embodied.envs.pinpad:PinPad',
      'langroom': 'embodied.envs.langroom:LangRoom',
      'procgen': 'embodied.envs.procgen:ProcGen',
      'bsuite': 'embodied.envs.bsuite:BSuite',
      'memmaze': lambda task, **kw: from_gym.FromGym(
          f'MemoryMaze-{task}-v0', **kw),
  }[suite]
  if isinstance(ctor, str):
    module, cls = ctor.split(':')
    module = importlib.import_module(module)
    ctor = getattr(module, cls)
  kwargs = config.env.get(suite, {})
  kwargs.update(overrides)
  if kwargs.pop('use_seed', False):
    kwargs['seed'] = hash((config.seed, index)) % (2 ** 32 - 1)
  if kwargs.pop('use_logdir', False):
    kwargs['logdir'] = elements.Path(config.logdir) / f'env{index}'
  env = ctor(task, **kwargs)
  return wrap_env(env, config)


def wrap_env(env, config):
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.NormalizeAction(env, name)
  env = embodied.wrappers.UnifyDtypes(env)
  env = embodied.wrappers.CheckSpaces(env)
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.ClipAction(env, name)
  return env


def make_stream(config, replay, mode):
  fn = bind(replay.sample, config.batch_size, mode)
  stream = embodied.streams.Stateless(fn)
  stream = embodied.streams.Consec(
      stream,
      length=config.batch_length if mode == 'train' else config.report_length,
      consec=config.consec_train if mode == 'train' else config.consec_report,
      prefix=config.replay_context,
      strict=(mode == 'train'),
      contiguous=True)

  return stream


if __name__ == '__main__':
  main()
