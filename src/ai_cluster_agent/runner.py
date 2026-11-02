"""Launch normalized scenarios with managed GPU services and a real NS-3 runtime."""
import contextlib
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from .cli import ROOT
from .scenario import normalize
from .gpu_service import managed_gpu


def run_scenario(path, wall_timeout=900, cluster_config_override=None):
    cluster,effective=normalize(path, cluster_config_override)
    binary=ROOT/'runs/bin/dag-runtime'; build=ROOT/'runs/bin/dag-runtime.build.json'
    if not binary.is_file() or not build.is_file():raise ValueError('build runtime first: ./scripts/build-runtime.sh')
    manifest=json.loads(build.read_text())
    if manifest['ns3_root']!=str(Path(cluster['paths']['ns3_root']).resolve()):raise ValueError('runtime linked against a different NS-3 checkout; rebuild with NS3_ROOT')
    for name,sha in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('runtime source changed; rebuild: ./scripts/build-runtime.sh')
    if hashlib.sha256(binary.read_bytes()).hexdigest()!=manifest['binary_sha256']:raise ValueError('runtime binary changed; rebuild to record its provenance')
    directory=ROOT/'runs'/('runtime-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(); result=directory/'result.json'
    (directory/'scenario-original.json').write_text(Path(path).read_text())
    hashes={}
    for binding in effective['trace_inputs'].values():
        for filename in [binding['commandlist'],*binding['kernel_files']]:
            if filename not in hashes:hashes[filename]=hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    for gpu in cluster['gpu_profiles'].values():
        for filename in [gpu['gpu_config'],gpu['trace_config']]:
            if Path(filename).is_file():hashes[filename]=hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    run_manifest={'cluster_config':cluster,'build':manifest,'input_sha256':hashes,'source_scenario':str(Path(path).resolve()),'mode':'native_edge_reference','status':'starting'}
    (directory/'manifest.json').write_text(json.dumps(run_manifest,indent=2))
    clock=time.monotonic(); returncode=1
    try:
        with contextlib.ExitStack() as stack:
            ports={}
            for gpu_id in effective['used_gpus']:
                client,port=stack.enter_context(managed_gpu(cluster,directory/gpu_id,gpu_id=gpu_id))
                client.request({'cmd':'bye'},'bye');ports[gpu_id]=port
            effective['gpu_ports']=ports
            (directory/'effective.json').write_text(json.dumps(effective,indent=2))
            command=[str(binary),f'--scenario={directory / "effective.json"}',f'--output={result}']
            run_manifest['command']=command
            with (directory/'runtime.log').open('w') as log:
                process=subprocess.run(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT,timeout=wall_timeout)
                returncode=process.returncode
    except (OSError,RuntimeError,subprocess.SubprocessError) as error:
        result.write_text(json.dumps({'passed':False,'error':str(error),'status':'launch_or_wall_timeout_failure'},indent=2))
    run_manifest.update(returncode=returncode,wall_seconds=time.monotonic()-clock,status='complete' if returncode==0 else 'failed')
    (directory/'manifest.json').write_text(json.dumps(run_manifest,indent=2))
    if not result.is_file():result.write_text(json.dumps({'passed':False,'error':'runtime did not produce a result'}))
    value=json.loads(result.read_text());passed=returncode==0 and value.get('passed',False)
    return {'passed':passed,'result':str(result),'run_directory':str(directory),'metrics':value.get('metrics',{}),'error':value.get('error','')}
