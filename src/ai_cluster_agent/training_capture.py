"""Actual two-process CPU training evidence. Never a GPU instruction template.

PyTorch is an optional capture dependency, not a dependency of core imports.
All profiling timestamps and outcomes are offline evidence only.
"""
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
from datetime import timedelta

from .trace_catalog import sha256
from .job_workload import dump


def digest_vector(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def environment():
    import torch
    import torch.distributed as dist
    device_count = torch.cuda.device_count()
    devices = []
    for index in range(device_count):
        try:
            name = torch.cuda.get_device_name(index)
            capability = list(torch.cuda.get_device_capability(index))
        except Exception as error:
            name = None
            capability = None
            devices.append({'index': index, 'name': name, 'capability': capability,
                            'query_error': str(error)})
            continue
        devices.append({'index': index, 'name': name, 'capability': capability})
    blockers = [] if device_count >= 2 else ['fewer_than_two_visible_cuda_devices']
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'torch_version': torch.__version__, 'cuda_build': torch.version.cuda,
            'cuda_version': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
            'cuda_device_count': device_count, 'device_count': device_count,
            'cuda_devices': devices, 'gpus': devices,
            'gloo_available': dist.is_gloo_available(), 'cpu': platform.processor(),
            'platform': platform.platform(), 'gpu_capture_blockers': blockers,
            'boundary': 'CUDA build or NCCL availability does not prove usable hardware'}


def worker(rank, world, directory):
    import torch
    import torch.distributed as dist
    from torch.profiler import profile, ProfilerActivity, record_function
    root = Path(directory)
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    config = json.loads((root/'config.json').read_text())
    dist.init_process_group('gloo', init_method=(root/'rendezvous').as_uri(),
                            rank=rank, world_size=world, timeout=timedelta(seconds=45))
    try:
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
        optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'])
        steps = []; events = []
        def emit(stage, phase, depends_on):
            events.append({'seq': len(events), 'id': stage+':'+phase, 'stage': stage,
                           'phase': phase, 'depends_on': depends_on})
        def params():
            return torch.cat([p.detach().view(-1) for p in model.parameters()]).tolist()
        initial = params()
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            previous = []
            for step in range(config['iterations']):
                compute = f'compute-{step}'; collective = f'allreduce-{step}'; update = f'optimizer-{step}'
                before = params()
                emit(compute, 'begin', previous)
                with record_function(compute):
                    generator = torch.Generator().manual_seed(10000+100*step+rank)
                    x = torch.randn(4, 8, generator=generator)
                    y = torch.randn(4, 4, generator=generator)
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(model(x), y)
                    loss.backward()
                emit(compute, 'complete', [compute+':begin'])
                flat = torch.cat([p.grad.detach().view(-1) for p in model.parameters()])
                local = flat.tolist()
                emit(collective, 'begin', [compute+':complete'])
                with record_function(collective):
                    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                    flat.div_(world)
                emit(collective, 'complete', [collective+':begin'])
                averaged = flat.tolist()
                emit(update, 'begin', [collective+':complete'])
                with record_function(update):
                    offset = 0
                    for p in model.parameters():
                        size = p.numel(); p.grad.copy_(flat[offset:offset+size].view_as(p)); offset += size
                    optimizer.step()
                emit(update, 'complete', [update+':begin'])
                previous = [update+':complete']
                steps.append({'iteration': step, 'loss': float(loss.detach()),
                              'input_shape': list(x.shape), 'target_shape': list(y.shape),
                              'local_gradient': local, 'averaged_gradient': averaged,
                              'parameters_before': before, 'parameters_after': params(),
                              'communication': {'operation': 'allreduce', 'reduction': 'SUM',
                                  'postprocessing': 'divide_by_world_size', 'ranks': list(range(world)),
                                  'dtype': str(flat.dtype), 'numel': flat.numel(),
                                  'bytes': flat.numel()*flat.element_size(),
                                  'byte_semantics': 'input_bytes_per_rank', 'backend': 'gloo'}})
        prof.export_chrome_trace(str(root/f'rank-{rank}.compute.json'))
        dump(root/f'rank-{rank}.json', {'rank': rank, 'world_size': world,
              'device': 'cpu', 'model': config['model'], 'initial_parameters': initial,
              'final_parameters_sha256': digest_vector(params()), 'steps': steps, 'events': events})
    finally:
        dist.destroy_process_group()


def capture_cpu(output, iterations=2):
    if type(iterations) is not int or iterations <= 0:
        raise ValueError('positive integer iterations required')
    import torch.multiprocessing as mp
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('capture output directory exists')
    output.mkdir(parents=True)
    dump(output/'environment.json', environment())
    config = {'schema_version': 1, 'model': 'tiny_mlp_8_16_4', 'workload': 'tiny_mlp_training',
              'rank_count': 2, 'iterations': iterations, 'learning_rate': 0.01,
              'input_shape': [4, 8], 'target_shape': [4, 4], 'dtype': 'float32',
              'model_seed': 1234, 'data_seed': '10000 + 100*iteration + rank',
              'data_source': 'explicit seeded random tensors; real training on synthetic inputs',
              'optimizer': 'SGD without momentum', 'backend': 'gloo', 'device': 'cpu',
              'gradient_synchronization': 'explicit blocking flattened all_reduce SUM then mean; no DDP bucket inference'}
    dump(output/'config.json', config)
    shutil.copyfile(__file__, output/'training_capture.source.py')
    try:
        mp.spawn(worker, args=(2, str(output)), nprocs=2, join=True)
    except Exception as error:
        dump(output/'failure.json', {'status': 'capture_failed', 'error': str(error)})
        raise
    artifacts = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'rendezvous'}
    manifest = {'schema_version': 1, 'kind': 'observed_training_capture',
                'status': 'cpu_training_observed_gpu_trace_missing', 'artifacts': artifacts,
                'rank_count': 2, 'device': 'cpu', 'framework': 'pytorch',
                'capture_tool': 'torch.profiler CPU and source-level blocking collective instrumentation',
                'gpu_template_bindable': False, 'missing': ['per-rank GPU SASS instruction traces', 'GPU capture hardware/architecture evidence'],
                'boundary': 'real CPU training/collective observations; no simulated GPU duration, no production BERT, no GPU template'}
    dump(output/'manifest.json', manifest)
    return manifest


def verify_capture(directory):
    """Independent arithmetic/event/profile checks; no import of torch, no wall-time model."""
    root = Path(directory).resolve()
    m = json.loads((root/'manifest.json').read_text())
    if m.get('kind') != 'observed_training_capture' or m.get('schema_version') != 1:
        raise ValueError('unsupported training capture schema')
    required = {'config.json', 'environment.json', 'training_capture.source.py'} | {
        f'rank-{r}{suffix}' for r in range(2) for suffix in ['.json', '.compute.json']}
    if not required.issubset(m['artifacts']):
        raise ValueError('missing capture evidence')
    for name, digest in m['artifacts'].items():
        if Path(name).name != name or sha256(root/name) != digest:
            raise ValueError('capture artifact digest mismatch')
    config = json.loads((root/'config.json').read_text())
    if (config['rank_count'] != 2 or config['model'] != 'tiny_mlp_8_16_4' or config['device'] != 'cpu'
            or config['input_shape'] != [4, 8] or config['target_shape'] != [4, 4]
            or config['dtype'] != 'float32' or config['learning_rate'] != 0.01
            or type(config['iterations']) is not int or config['iterations'] <= 0
            or m['rank_count'] != 2 or m['device'] != 'cpu'):
        raise ValueError('unsupported captured model/device/ranks')
    ranks = [json.loads((root/f'rank-{r}.json').read_text()) for r in range(2)]
    n = 212  # 8*16+16 + 16*4+4, independently derived from declared model.
    for r, value in enumerate(ranks):
        if value['rank'] != r or value['world_size'] != 2 or value['device'] != 'cpu' or value['model'] != config['model']:
            raise ValueError('capture rank/model/device mismatch')
        if len(value['initial_parameters']) != n or len(value['steps']) != config['iterations']:
            raise ValueError('capture parameter/iteration mismatch')
        events = value['events']; previous = []; expected = []
        for i in range(config['iterations']):
            for stage in [f'compute-{i}', f'allreduce-{i}', f'optimizer-{i}']:
                for phase in ['begin', 'complete']:
                    event = {'seq': len(expected), 'id': stage+':'+phase, 'stage': stage,
                             'phase': phase, 'depends_on': previous}
                    expected.append(event); previous = [event['id']]
        if events != expected:
            raise ValueError('capture causal event order mismatch')
        prof = json.loads((root/f'rank-{r}.compute.json').read_text())
        names = [e.get('name') for e in prof['traceEvents'] if e.get('ph') == 'X']
        markers = [e['stage'] for e in events if e['phase'] == 'begin']
        if any(names.count(stage) != 1 for stage in markers) or not {'aten::linear', 'aten::mse_loss', 'aten::mse_loss_backward', 'aten::mm'}.issubset(names):
            raise ValueError('compute profiler markers/operators missing')
        intervals = [next(e for e in prof['traceEvents'] if e.get('ph') == 'X' and e.get('name') == stage) for stage in markers]
        for event in intervals:
            if not math.isfinite(event['ts']) or not math.isfinite(event['dur']) or event['dur'] <= 0:
                raise ValueError('invalid profiler interval')
        if any(a['ts']+a['dur'] > b['ts']+0.001 for a,b in zip(intervals, intervals[1:])):
            raise ValueError('profiler causal intervals overlap or reverse')
        if not any('allreduce' in name.lower() for name in names if isinstance(name, str) and name not in markers):
            raise ValueError('profiler collective operator missing')
    if ranks[0]['initial_parameters'] != ranks[1]['initial_parameters']:
        raise ValueError('rank initial parameters differ')
    for i in range(config['iterations']):
        steps = [r['steps'][i] for r in ranks]
        for r, s in enumerate(steps):
            if s['iteration'] != i or not math.isfinite(s['loss']) or s['input_shape'] != config['input_shape'] or s['target_shape'] != config['target_shape']:
                raise ValueError('capture model step metadata mismatch')
            comm = s['communication']
            expected = {'operation': 'allreduce', 'reduction': 'SUM', 'postprocessing': 'divide_by_world_size',
                        'ranks': [0, 1], 'dtype': 'torch.float32', 'numel': n, 'bytes': n*4,
                        'byte_semantics': 'input_bytes_per_rank', 'backend': 'gloo'}
            if comm != expected:
                raise ValueError('collective metadata/bytes mismatch')
            for key in ['local_gradient', 'averaged_gradient', 'parameters_before', 'parameters_after']:
                if len(s[key]) != n or any(not math.isfinite(v) for v in s[key]):
                    raise ValueError('invalid captured tensor')
            before = ranks[r]['initial_parameters'] if i == 0 else ranks[r]['steps'][i-1]['parameters_after']
            if s['parameters_before'] != before or s['parameters_before'] == s['parameters_after']:
                raise ValueError('optimizer state chain mismatch or no update')
            for before, grad, after in zip(s['parameters_before'], s['averaged_gradient'], s['parameters_after']):
                if not math.isclose(after, before-config['learning_rate']*grad, rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError('SGD update mismatch')
        if steps[0]['averaged_gradient'] != steps[1]['averaged_gradient'] or steps[0]['parameters_after'] != steps[1]['parameters_after']:
            raise ValueError('rank gradient/optimizer replicas differ')
        for a, b, mean in zip(steps[0]['local_gradient'], steps[1]['local_gradient'], steps[0]['averaged_gradient']):
            if not math.isclose(mean, (a+b)/2, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError('collective result is not rank gradient mean')
    for value in ranks:
        if value['final_parameters_sha256'] != digest_vector(value['steps'][-1]['parameters_after']):
            raise ValueError('final parameter digest mismatch')
    if m['gpu_template_bindable'] is not False or m['status'] != 'cpu_training_observed_gpu_trace_missing':
        raise ValueError('CPU evidence cannot be a GPU template')
    return {'schema_version': 1, 'status': 'cpu_training_evidence_checked', 'capture_manifest_sha256': sha256(root/'manifest.json'),
            'checks': {'source_and_artifact_hashes': True, 'rank_model_shapes': True,
                       'compute_profiler_operators': True, 'causal_event_order': True,
                       'collective_bytes': True, 'gradient_mean': True, 'optimizer_updates_and_replicas': True},
            'iterations': config['iterations'], 'rank_count': 2, 'gradient_elements': n, 'input_bytes_per_rank_per_collective': n*4,
            'gpu_template_bindable': False, 'missing': m['missing'],
            'boundary': 'independent observed CPU evidence checks; not GPU SASS verification or measured GPU duration'}
