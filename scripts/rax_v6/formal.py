"""Isolated code-only V6 batches. Run in a fresh IsaacGym process per session and seed.
With no seed, compare predictions to the submitted rehearsal, without a simulator.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import select
import subprocess
import time
from types import SimpleNamespace
import uuid

from archive import digest, frozen, motion, read
import numpy as np
from services.eureka_spin import benchmark as spec

RAX = Path.home() / 'rax-v6-host'
TRIALS = sorted((RAX / 'runtime/auto-research').glob('*/operator-input.json'))
SDK = RAX / 'auto_research_agent/api/runtime.py'
RANK = Path('logs/eureka_pen_spin/v6_rank')
OUT = Path('logs/eureka_pen_spin/v7_formal')


class Robot:
    """One fresh offline Docker container, SDK and output filesystem per case."""
    def __init__(self, bundle, info, folder, i):
        self.id = uuid.uuid4().hex
        self.name = 'v7-' + self.id
        project = '/workspace/' + info['workspace_path']
        self.log = (folder / ('case%d.log' % i)).open('xb')
        self.pending = None
        self.queue = []
        self.closed = False
        self.error = None
        cmd = ['docker','run','--rm','-i','--pull=never','--name',self.name,'--network=none',
               '--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges',
               '--ipc=private','--pids-limit=256','--memory=8192m','--memory-swap=8192m','--cpus=4',
               '--ulimit','core=0','--ulimit','nofile=128:128','--log-driver=none','--init',
               '--tmpfs','/tmp:rw,nosuid,nodev,noexec,size=1024m,mode=1777',
               '--tmpfs','/workspace/output:rw,nosuid,nodev,noexec,size=1024m,mode=1777',
               '-v',str(bundle)+':'+project+':ro','-v',str(SDK)+':/workspace/api/runtime.py:ro',
               '-w','/workspace','-e','HOME=/workspace','-e','PYTHONPATH=/workspace:'+project,
               '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONNOUSERSITE=1','-e','PIP_NO_INDEX=1',
               '-e','HF_HUB_OFFLINE=1','-e','WANDB_MODE=disabled']
        for name in ('OMP','OPENBLAS','MKL','NUMEXPR'):
            cmd += ['-e', name+'_NUM_THREADS=4']
        cmd += ['--entrypoint','/usr/local/bin/python',info['image'],'-u','/workspace/api/runtime.py',
                'formal',project,'controller.py']
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
        self.buffer = b''

    def request(self):
        while True:
            while b'\n' not in self.buffer:
                if not select.select([self.p.stdout], [], [], 180)[0]:
                    raise TimeoutError('no controller response')
                chunk = os.read(self.p.stdout.fileno(), 65536)
                if not chunk:
                    return None
                self.buffer += chunk
                if len(self.buffer) > 2**20:
                    raise ValueError('oversized request')
            line, self.buffer = self.buffer.split(b'\n', 1)
            msg = json.loads(line)
            if msg['method'] == 'logs/write':
                self.log.write(line+b'\n')
                continue
            self.pending = msg['id']
            if msg['method'] == 'initialize':
                self.reply({'protocolVersion':'2025-06-18','capabilities':{'tools':{}},
                            'serverInfo':{'name':'rax-controller','version':'1.0'}}, raw=True)
                continue
            assert msg['method'] == 'tools/call'
            args = msg['params'].get('arguments', {})
            name = msg['params']['name']
            spec.validate(name, args)
            return name, args

    def reply(self, value, raw=False):
        result = value if raw else {'content':[{'type':'text','text':json.dumps(value, allow_nan=False)}]}
        payload = json.dumps({'jsonrpc':'2.0','id':self.pending,'result':result}).encode()+b'\n'
        while payload:
            payload = payload[self.p.stdin.write(payload):]
        self.pending = None

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','kill',self.name], timeout=20)
            self.p.wait(timeout=30)
        self.log.close()
        self.closed = True

    def advance(self, obs, step, goals, done, held, success):
        if self.closed:
            return [0.]*20
        if self.queue and not done:
            return self.queue.pop(0)
        packet = dict(state=obs, episode_id=self.id, step_id=step, goals=goals, done=done,
                      sustained=success, task_complete=success, episode_ended=done,
                      task=spec.TASK, instruction=spec.INSTRUCTION,
                      episode_limits=dict(episode_step_limit=598, remaining_episode_steps=598-step),
                      end_reason=('timeout' if held else 'drop') if done else None)
        if self.pending is not None:
            self.reply(packet)
        while True:
            msg = self.request()
            if msg is None:
                self.close()
                if not done or self.p.returncode:
                    self.error = 'exit %d at step %d' % (self.p.returncode, step)
                return [0.]*20
            name, args = msg
            if name == 'eureka_status':
                self.reply(dict(spec.schema(), task=spec.TASK, instruction=spec.INSTRUCTION, episode_id=self.id,
                                step_id=step, active=True, finished=done, episode_ended=done))
            elif name == 'eureka_observe':
                self.reply(packet)
            else:
                assert not done
                self.queue = args['actions']
                return self.queue.pop(0)


def check(root, folder):
    info, path, rehearsal = frozen(root)
    assert digest(SDK) == info['runtime_sha256']
    robot = Robot(path, info, folder, 0)
    source = root / 'native' / rehearsal['episode_id'] / 'trace.npz'
    with np.load(source) as trace:
        n = int(trace['length'][0])
        obs = trace['obs'][0]
        goals = 0
        for t in range(n):
            action = robot.advance(obs[t].tolist(), t, goals, False, False, False)
            np.testing.assert_array_equal(np.clip(np.array(action, dtype='f'), -1, 1), trace['actions'][0,t])
            goals += int(trace['goal'][t,0])
        # The trace stores pre-action observations only. No action is requested after termination.
        robot.advance(obs[-1].tolist(), n, goals, True, bool(trace['completed'][0]), rehearsal['task_complete'])
        assert robot.closed and not robot.error
    return dict(sha256=info['sha256'], matched_steps=n, trace_sha256=digest(source))


def score(number, seed, folder, roots):
    from services.eureka_spin.server import Session
    start = time.monotonic()
    for j, root in enumerate(roots, 1):
        info, _, _ = frozen(root)
        assert digest(SDK) == info['runtime_sha256']
        assert info['sha256'] == read(OUT / ('check%d' % j), 'summary')['sha256']
        assert info['sha256'] == read(OUT, 'freeze')[str(j)]
    info, path, _ = frozen(roots[number-1])
    manifest = RANK / ('eureka_pen_spin_v6_confirmation_s%d.yaml' % seed)
    assert digest(manifest) == read(RANK, 'protocol')['manifests'][str(seed)]
    reference = read(RANK, 's%d_hold' % seed)['episodes']
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        robots = list(pool.map(lambda i: Robot(path, info, folder, i), range(64)))
    try:
        sim = Session(SimpleNamespace(manifest=str(manifest), parity=True, episode='private', output=folder))
        for t in range(599):
            obs = sim.obs.cpu().tolist()
            done = (~sim.live).cpu().tolist()
            held = sim.completed.cpu().tolist()
            goals = sim.goals.cpu().tolist()
            tail = sim.tail.cpu().tolist()
            actions = [r.advance(obs[i], t, goals[i], done[i], held[i], held[i] and tail[i] >= 60)
                       for i, r in enumerate(robots)]
            if all(done):
                break
            assert t < 598
            sim.step(actions)
        assert all(r.closed for r in robots)
        sim._write_summary('formal')
    finally:
        for r in robots:
            if not r.closed:
                r.close()
    rows = []
    with np.load(folder/'trace.npz') as trace:
        data = {k: trace[k] for k in ('length','spin_rate','goal','obs','completed')}
        for i, r in enumerate(robots):
            record = dict(case_id=reference[i]['case_id'], task_hash=reference[i]['task_hash'], error=r.error)
            record.update(motion(data, i) if not r.error else dict(sustained=False))
            rows.append(record)
    return dict(session=number, seed=seed, manifest_sha256=digest(manifest), bundle_sha256=info['sha256'],
                trace_sha256=digest(folder/'trace.npz'), seconds=time.monotonic()-start, episodes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=int, choices=(1,2,3))
    parser.add_argument('seed', type=int, nargs='?', choices=range(7100,7104))
    args = parser.parse_args()
    roots = [p.parent for p in TRIALS]
    assert len(roots) == 3
    folder = OUT / (('session%d_s%d' % (args.session,args.seed)) if args.seed else 'check%d' % args.session)
    folder.mkdir(parents=True, exist_ok=False)
    result = score(args.session, args.seed, folder, roots) if args.seed else check(roots[args.session-1], folder)
    (folder/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(folder, 'verified', flush=True)
    os._exit(0)
