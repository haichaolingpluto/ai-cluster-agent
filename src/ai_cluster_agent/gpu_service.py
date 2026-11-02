"""Managed native daemon and strict v2 reference RPC client for integration tests."""
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from .cli import ROOT, gpu_command, simulator_env

class GpuClient:
    def __init__(self, sock):
        self.sock = sock
        sock.settimeout(60)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.file = sock.makefile('rwb', buffering=0)
        self.hello = self.recv()
        if self.hello.get('version') != 2 or not self.hello.get('reference_event_step'):
            raise RuntimeError('rebuild daemon: reference protocol v2 required')

    def recv(self):
        line = self.file.readline()
        if not line: raise RuntimeError('GPU daemon disconnected')
        event = json.loads(line)
        if event['event'] == 'error': raise RuntimeError(event['message'])
        return event

    def request(self, value, terminal):
        self.file.write(json.dumps(value, separators=(',', ':')).encode()+b'\n')
        events=[]
        for _ in range(1024):
            event=self.recv(); events.append(event)
            if event['event']==terminal: return events
        raise RuntimeError('missing terminal RPC response')

    def close(self):
        self.file.close(); self.sock.close()

@contextlib.contextmanager
def managed_gpu(config, directory, gpu_id='gpu-0', reset_mode='none', profile=None, limit_cycles=None, clock_domains=None):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(json.dumps(config))
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1',0)); port=reserve.getsockname()[1]
    gpu=next(g for n in cfg['nodes'] for g in n['gpus'] if g['id']==gpu_id)
    gpu['port']=port
    if profile: gpu['profile']=profile
    profile_data=cfg['gpu_profiles'][gpu['profile']]
    import shutil
    for source in Path(profile_data['gpu_config']).parent.iterdir():
        if source.is_file(): shutil.copy2(source,directory/source.name)
    command=gpu_command(cfg,gpu_id,directory)
    command[command.index('--reset-mode')+1]=reset_mode
    if limit_cycles is not None: command += ['-gpgpu_max_cycle', str(limit_cycles)]
    if clock_domains is not None: command += ['-gpgpu_clock_domains', clock_domains]
    log=(directory/'daemon.log').open('w')
    import hashlib
    binary_sha = hashlib.sha256(Path(command[0]).read_bytes()).hexdigest()
    library_path=Path(cfg['paths']['gpu_library_dir'])/'libcudart.so'
    library_sha=hashlib.sha256(library_path.read_bytes()).hexdigest()
    (directory/'manifest.json').write_text(json.dumps({'config':cfg,'command':command,'binary_sha256':binary_sha,'simulator_library_sha256':library_sha},indent=2))
    process=subprocess.Popen(command,cwd=directory,env=simulator_env(cfg),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    client=None
    try:
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            if process.poll() is not None: raise RuntimeError(f'daemon exited {process.returncode}: {directory}/daemon.log')
            try:
                sock=socket.create_connection(('127.0.0.1',port),timeout=1)
                client=GpuClient(sock); break
            except ConnectionRefusedError: time.sleep(.05)
        if client is None: raise RuntimeError('GPU daemon startup timeout')
        yield client,port
    finally:
        if client: client.close()
        forced_kill=False
        if process.poll() is None:
            try: os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                forced_kill=True
                os.killpg(process.pid,signal.SIGKILL); process.wait(timeout=3)
        log.close()
        (directory/'shutdown.json').write_text(json.dumps({'pid':process.pid,'returncode':process.returncode,'forced_kill':forced_kill}))
