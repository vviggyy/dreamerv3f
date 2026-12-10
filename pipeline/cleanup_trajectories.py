#!/usr/bin/env python
"""One-time cleanup of eval trajectories on EXISTING nets (the retroactive twin
of pipeline step 13b). DRY-RUN BY DEFAULT: prints what it would delete and why.

Every trajectory dir under logdir/<net>/ is put in exactly one class:

  PROTECTED      net in KEEP_TRAJ_RUNS (read from pipeline/defaults.sh) or has a
                 .keep_trajectories file -> always kept
  ACTIVE         something in the net's dir changed in the last --active-hours,
                 or a queued/running job names the net -> kept (may still be in use)
  SIDE_DIR       not the pipeline's step-3 dir (trajectories_full, _mobson,
                 _vitalsonly_bak, vital_trajectories_more_cows, trajectories_seedN,
                 ...): made by a one-off command we can't reconstruct -> kept unless
                 --include-side (deleted WITHOUT a REGENERATE.sh)
  NO_PIPELINE    main dir of a net with no pipeline stamps (pre-pipeline runs) ->
                 kept unless --include-side
  NO_CKPT        ckpt/latest or config.yaml missing -> can't regenerate -> kept
  CKPT_CHANGED   ckpt/latest is NEWER than the trajectories (training was extended
                 after eval) -> regenerating would use a different net -> kept
  INCOMPLETE     full-activation trajectories but a reader step (4/5/7/9) has no
                 stamp -> analysis may still need them -> kept
  ELIGIBLE       everything else -> deleted by --apply (with REGENERATE.sh +
                 TRAJECTORIES_DELETED.txt, same as step 13b)

Regeneration for ELIGIBLE dirs relies on main.py inheriting the agent+env blocks
from the run's config.yaml (INFERENCE_SCRIPTS), plus the eval-only overrides the
pipeline applies on top (eval fixed_seed / disable_mobs / fixed_layout / seed),
read from hyperparams.txt.

Usage:
  python pipeline/cleanup_trajectories.py                 # dry-run report
  python pipeline/cleanup_trajectories.py --only 'cowmobsweep.*seed'   # subset
  python pipeline/cleanup_trajectories.py --apply --only REGEX         # delete
"""
import argparse, datetime, glob, json, os, re, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VITALS_ONLY_MB = 20   # mean episode pkl below this = vitals_only (no images/activations)
READER_STEPS = ['4', '5', '7', '9']
# Bookkeeping files written into every logdir by bulk ops (offload_replay.sh on
# 2026-12-08) -- not a sign the net is in use.
IGNORE_FOR_ACTIVITY = {'REPLAY_MOVED_TO_SCRATCH.txt'}


def keep_list():
    txt = open(os.path.join(REPO, 'pipeline', 'defaults.sh')).read()
    m = re.search(r'KEEP_TRAJ_RUNS="\$\{KEEP_TRAJ_RUNS:-([^}]*)\}"', txt)
    return set(m.group(1).split()) if m else set()


def dir_stats(d):
    eps = sorted(glob.glob(os.path.join(d, 'episode_*.pkl')))
    extra = [p for p in [os.path.join(d, 'all_episodes.pkl')] if os.path.exists(p)]
    sizes = [os.path.getsize(p) for p in eps + extra]
    newest = max((os.path.getmtime(p) for p in eps), default=0)
    return eps, extra, sum(sizes), newest


def stamps(net):
    s = os.path.join(net, '.pipeline_status')
    return {f[4:-5] for f in os.listdir(s) if f.startswith('step') and f.endswith('.done')} \
        if os.path.isdir(s) else set()


def hyperparams(net):
    hp = {}
    p = os.path.join(net, 'hyperparams.txt')
    if os.path.exists(p):
        for line in open(p):
            if '=' in line and not line.startswith('#'):
                k, v = line.rstrip('\n').split('=', 1)
                hp[k.strip()] = v.strip()
    return hp


def recently_touched(net, hours):
    cutoff = time.time() - hours * 3600
    for root, dirs, files in os.walk(net):
        dirs[:] = [x for x in dirs if x not in ('replay',)]
        for f in files:
            if f in IGNORE_FOR_ACTIVITY:
                continue
            try:
                if os.path.getmtime(os.path.join(root, f)) > cutoff:
                    return True
            except OSError:
                pass
    return False


def queued_job_text():
    try:
        out = subprocess.run(['squeue', '-u', os.environ.get('USER', ''), '-h', '-o', '%j %o %Z'],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        out = ''
    return out


def classify(net, tdir, keep, qtext, args):
    name = os.path.basename(net)
    eps, extra, nbytes, newest = dir_stats(tdir)
    info = dict(net=name, dir=os.path.basename(tdir), n=len(eps), gb=nbytes / 1e9, path=tdir,
                eps=eps, extra=extra)
    mean_mb = nbytes / max(len(eps), 1) / 1e6
    info['vitals_only'] = mean_mb < VITALS_ONLY_MB
    st = stamps(net)
    if name in keep or os.path.exists(os.path.join(net, '.keep_trajectories')):
        return 'PROTECTED', info, ''
    exempt = args.ignore_activity and re.search(args.ignore_activity, name)
    if not exempt and (recently_touched(net, args.active_hours) or (name and name in qtext)):
        return 'ACTIVE', info, f'modified <{args.active_hours}h ago or named by a queued job'
    if os.path.basename(tdir) != 'trajectories':
        return 'SIDE_DIR', info, 'not the pipeline step-3 dir; no reconstructable command'
    if not st:
        return 'NO_PIPELINE', info, 'no .pipeline_status stamps (pre-pipeline run)'
    latest = os.path.join(net, 'ckpt', 'latest')
    if not (os.path.exists(latest) and os.path.exists(os.path.join(net, 'config.yaml'))):
        return 'NO_CKPT', info, 'ckpt/latest or config.yaml missing'
    ck = os.path.join(net, 'ckpt', open(latest).read().strip())
    info['ckpt'] = ck
    rec = os.path.join(tdir, 'eval_ckpt.txt')
    if os.path.exists(rec):
        info['ckpt'] = open(rec).read().strip()
        if not os.path.isdir(info['ckpt']):
            return 'NO_CKPT', info, f'recorded eval ckpt gone: {info["ckpt"]}'
    elif not os.path.isdir(ck):
        return 'NO_CKPT', info, f'{ck} missing'
    elif os.path.getmtime(ck) > newest:
        return 'CKPT_CHANGED', info, (f'ckpt {os.path.basename(ck)} newer than trajectories '
                                      f'({datetime.date.fromtimestamp(newest)})')
    if '3' not in st:
        return 'INCOMPLETE', info, 'step 3 not stamped'
    missing = [s for s in READER_STEPS if s not in st]
    if missing and not info['vitals_only']:
        return 'INCOMPLETE', info, f'full activations but reader steps not stamped: {",".join(missing)}'
    note = 'vitals_only' if info['vitals_only'] else 'full activations'
    if missing:
        note += f' (behavior-only run; no {",".join(missing)})'
    return 'ELIGIBLE', info, note


def regen_cmd(net, info, hp):
    py = sys.executable
    configs = f'{hp.get("env", "crafter_small")} {hp.get("size", "size25m")}'
    o = [f'--configs {configs}', f'--logdir "{net}"', '--script eval_trajectory',
         f'--run.from_checkpoint "{info["ckpt"]}"',
         f'--eval_trajectory.num_episodes {info["n"]}',
         f'--eval_trajectory.save_path "{info["path"]}"',
         f'--eval_trajectory.vitals_only {info["vitals_only"]}',
         f'--seed {hp.get("eval_seed", "45")}']
    # The pipeline's eval-only overrides on top of the training env (lib.sh _build_env_args):
    for key, flag in [('eval_fixed_seed', 'fixed_seed'), ('eval_disable_mobs', 'disable_mobs'),
                      ('eval_fixed_layout', 'fixed_layout')]:
        if key in hp:
            o.append(f'--env.crafter.{flag} {hp[key]}')
    o.append('--jax.platform cpu')
    return f'"{py}" dreamerv3/main.py \\\n    ' + ' \\\n    '.join(o)


def apply_one(net, info, hp):
    tdir, name = info['path'], os.path.basename(net)
    cmd = regen_cmd(net, info, hp) if 'ckpt' in info else None
    now = datetime.datetime.now().isoformat(timespec='seconds')
    if cmd:
        with open(os.path.join(tdir, 'REGENERATE.sh'), 'w') as f:
            f.write(f'''#!/bin/bash
#SBATCH --job-name=regen_traj_{name}
#SBATCH --partition=day
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output={REPO}/logs/regen_traj_%j.out
# Regenerates the eval trajectories deleted by pipeline/cleanup_trajectories.py on {now}.
# Agent + env settings are inherited from {net}/config.yaml by main.py; the
# eval-only overrides come from hyperparams.txt. NOT bit-identical to the deleted
# rollouts (CPU float nondeterminism; tested 2026-12-10), statistically equivalent.
set -e
cd "{REPO}"
{cmd}
echo "{info['ckpt']}" > "{tdir}/eval_ckpt.txt"
rm -f "{tdir}/TRAJECTORIES_DELETED.txt"
echo "Regenerated {tdir}"
''')
        os.chmod(os.path.join(tdir, 'REGENERATE.sh'), 0o755)
    with open(os.path.join(tdir, 'TRAJECTORIES_DELETED.txt'), 'w') as f:
        f.write(f'deleted={now}\nby=pipeline/cleanup_trajectories.py\nepisodes={info["n"]}\n'
                f'freed_gb={info["gb"]:.1f}\neval_ckpt={info.get("ckpt", "n/a")}\n'
                f'eval_ckpt_source=ckpt/latest at deletion time (older than the trajectories)\n'
                f'regenerate={"sbatch " + tdir + "/REGENERATE.sh" if cmd else "NOT reconstructable"}\n')
    for p in info['eps'] + info['extra']:
        os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--logdir', default=os.path.join(REPO, 'logdir'))
    ap.add_argument('--only', default='', help='regex on net name')
    ap.add_argument('--active-hours', type=float, default=48)
    ap.add_argument('--include-side', action='store_true',
                    help='also delete SIDE_DIR / NO_PIPELINE dirs (no REGENERATE.sh possible)')
    ap.add_argument('--ignore-activity', default='',
                    help='regex of nets to classify on their stamps even if recently modified '
                         '(e.g. sweep nets whose analysis just finished)')
    ap.add_argument('--include-incomplete', action='store_true',
                    help='also delete INCOMPLETE dirs (analysis unfinished; REGENERATE.sh still written)')
    ap.add_argument('--apply', action='store_true', help='actually delete (default: dry-run)')
    args = ap.parse_args()

    keep, qtext = keep_list(), queued_job_text()
    rows = []
    for net in sorted(glob.glob(os.path.join(args.logdir, '*'))):
        if not os.path.isdir(net) or (args.only and not re.search(args.only, os.path.basename(net))):
            continue
        tdirs = sorted({d for d in glob.glob(os.path.join(net, '*trajectories*')) if os.path.isdir(d)})
        for td in tdirs:
            if not glob.glob(os.path.join(td, 'episode_*.pkl')):
                continue
            cls, info, why = classify(net, td, keep, qtext, args)
            rows.append((cls, info, why, net))

    order = ['ELIGIBLE', 'SIDE_DIR', 'NO_PIPELINE', 'INCOMPLETE', 'CKPT_CHANGED', 'NO_CKPT', 'ACTIVE', 'PROTECTED']
    print(f'KEEP_TRAJ_RUNS (defaults.sh): {" ".join(sorted(keep))}\n')
    for cls in order:
        sel = [r for r in rows if r[0] == cls]
        if not sel:
            continue
        print(f'== {cls}  ({len(sel)} dirs, {sum(r[1]["gb"] for r in sel):.0f} GB)')
        for _, info, why, _ in sel:
            print(f'   {info["gb"]:7.1f} GB  {info["n"]:4d} eps  {info["net"]}/{info["dir"]}   {why}')
        print()
    to_del = [r for r in rows if r[0] == 'ELIGIBLE' or
              (args.include_side and r[0] in ('SIDE_DIR', 'NO_PIPELINE')) or
              (args.include_incomplete and r[0] == 'INCOMPLETE')]
    print(f'Would delete: {len(to_del)} dirs, {sum(r[1]["gb"] for r in to_del):.0f} GB '
          f'(of {sum(r[1]["gb"] for r in rows):.0f} GB in {len(rows)} trajectory dirs)'
          f'{"" if args.include_side else "  [SIDE_DIR/NO_PIPELINE excluded; --include-side to add]"}')
    if not args.apply:
        print('DRY-RUN: nothing deleted. Re-run with --apply to delete.')
        return
    for _, info, _, net in to_del:
        apply_one(net, info, hyperparams(net))
        print(f'deleted {info["net"]}/{info["dir"]} ({info["gb"]:.1f} GB)')


if __name__ == '__main__':
    main()
