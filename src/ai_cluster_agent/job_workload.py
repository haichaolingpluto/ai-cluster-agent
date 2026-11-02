"""Job-level research candidates. Historical outcomes never enter online records.

This path does not compile simulator scenarios and does not use the legacy proxy.
"""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile
from collections import Counter

from .trace_catalog import sha256, inspect_commandlist
from .workload import number, table, JOB_COLUMNS, TASK_COLUMNS

INSTANCE_COLUMNS = ['job_name', 'task_name', 'inst_name', 'worker_name', 'job_id',
                    'status', 'start_time', 'end_time', 'machine']
TAG_COLUMNS = ['job_id', 'user', 'required_type', 'group_id', 'workload']
CANDIDATE_COLUMNS = ['job_name', 'job_id', 'arrival', 'total_gpu', 'gpu_instances',
                     'roles', 'required_type', 'workload', 'group_id']


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')


def jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in rows))


def positive_int(value, label, zero=False):
    n = number(value, label)
    if n != int(n) or n < (0 if zero else 1):
        raise ValueError('invalid_'+label)
    return int(n)


def role_request(row, memory_unit):
    n = positive_int(row['inst_num'], 'instances')
    gpu = number(row['plan_gpu'], 'GPU request') / 100
    cpu = number(row['plan_cpu'], 'CPU request') / 100
    mem = number(row['plan_mem'], 'memory request')
    if min(gpu, cpu, mem) < 0:
        raise ValueError('negative_request')
    if gpu != int(gpu):
        raise ValueError('fractional_gpu_request')
    return {'instances': n, 'gpu_per_instance': str(gpu),
            'cpu_cores_per_instance': str(cpu),
            'host_memory_per_instance': {'value': str(mem), 'unit': memory_unit}}


def checked_artifact(item, root):
    path = (root / item['path']).resolve()
    if sha256(path) != item['sha256']:
        raise ValueError('template artifact digest mismatch')
    return path


def validate_template(path):
    """Validate integrity, DAG, rank coverage and explicit provenance, not hardware accuracy."""
    path = Path(path).resolve()
    t = json.loads(path.read_text())
    if t.get('schema_version') != 1 or t.get('kind') != 'ai_job_template':
        raise ValueError('unsupported AI template contract; legacy proxies are not AI templates')
    if t.get('status') not in {'verified', 'synthetic'}:
        raise ValueError('template status must be verified or synthetic')
    ranks = positive_int(t['rank_count'], 'rank_count')
    if not t.get('workload') or not t.get('description'):
        raise ValueError('template workload and description required')
    if 'required_gpu_type' not in t or (t['required_gpu_type'] is not None and not isinstance(t['required_gpu_type'], str)):
        raise ValueError('explicit requested GPU type or null required')
    source = t['source']
    if source.get('kind') != ('training_capture' if t['status'] == 'verified' else 'explicit_synthetic'):
        raise ValueError('template provenance/status mismatch')
    if not source.get('description') or not source.get('artifacts'):
        raise ValueError('template source evidence required')
    for artifact in source['artifacts']:
        checked_artifact(artifact, path.parent)
    mappings = t['rank_mapping']
    if any(type(m['rank']) is not int for m in mappings) or sorted(m['rank'] for m in mappings) != list(range(ranks)):
        raise ValueError('rank coverage mismatch')
    slots = set()
    for m in mappings:
        slot = (m['role'], positive_int(m['instance'], 'instance_index', True),
                positive_int(m['gpu_slot'], 'gpu_slot', True))
        if slot in slots:
            raise ValueError('duplicate rank slot')
        slots.add(slot)
    resources = t['resources_by_role']
    expected_slots = set()
    for role, req in resources.items():
        if set(req) != {'instances', 'gpu_per_instance', 'cpu_cores_per_instance', 'host_memory_per_instance'}:
            raise ValueError('unsupported template resource fields')
        n = positive_int(req['instances'], 'instances')
        g = positive_int(req['gpu_per_instance'], 'GPU request', True)
        if number(req['cpu_cores_per_instance'], 'CPU request') < 0:
            raise ValueError('negative_request')
        mem = req['host_memory_per_instance']
        if mem['unit'] not in {'GB', 'GiB'} or number(mem['value'], 'memory request') < 0:
            raise ValueError('invalid_memory_request')
        expected_slots.update((role, i, k) for i in range(n) for k in range(g))
    if slots != expected_slots:
        raise ValueError('rank/resource mapping mismatch')
    stages = t['stages']
    seen = set(); computed = set(); upstream_compute = {}
    for s in stages:
        if not s.get('id') or s['id'] in seen or not set(s['depends_on']).issubset(seen):
            raise ValueError('stages must be a unique topologically ordered DAG')
        if len(set(s['depends_on'])) != len(s['depends_on']):
            raise ValueError('duplicate stage dependency')
        upstream = set().union(*(upstream_compute[d] for d in s['depends_on']))
        participants = s['ranks']
        if not participants or len(set(participants)) != len(participants) or any(type(r) is not int or r not in range(ranks) for r in participants):
            raise ValueError('invalid stage ranks')
        if s['kind'] == 'compute':
            trace = s['trace']; commandlist = checked_artifact(trace, path.parent)
            inspected = inspect_commandlist(commandlist)
            kernels = [{'sha256': k['sha256'], 'binary_version': k['binary_version']} for k in inspected['kernels']]
            if kernels != trace['kernels'] or inspected['binary_versions'] != trace['hardware']['binary_versions']:
                raise ValueError('trace kernel digest or architecture mismatch')
            if not trace['hardware'].get('capture_gpu') or not trace['hardware'].get('model_profile'):
                raise ValueError('trace hardware labels required')
            computed.update(participants); upstream.update(participants)
        elif s['kind'] == 'communication':
            if s['operation'] not in {'allreduce', 'allgather', 'reduce_scatter', 'broadcast', 'p2p'}:
                raise ValueError('unsupported communication operation')
            positive_int(s['bytes'], 'communication_bytes')
            if s['byte_semantics'] != 'input_bytes_per_rank' or len(participants) < 2 or not s['depends_on']:
                raise ValueError('communication bytes/participants/dependencies required')
            if not set(participants).issubset(upstream):
                raise ValueError('communication requires causal compute for all participants')
            if s['operation'] == 'p2p' and len(participants) != 2:
                raise ValueError('p2p requires two ranks')
            if s['operation'] == 'broadcast' and s.get('root_rank') not in participants:
                raise ValueError('broadcast root rank required')
        else:
            raise ValueError('unsupported template stage kind')
        seen.add(s['id']); upstream_compute[s['id']] = upstream
    if computed != set(range(ranks)) or not any(s['kind'] == 'communication' for s in stages):
        raise ValueError('AI template requires compute coverage and explicit communication')
    if t['status'] == 'verified':
        report_path = checked_artifact(t['verification'], path.parent)
        report = json.loads(report_path.read_text())
        stage_digest = hashlib.sha256(json.dumps(stages, sort_keys=True).encode()).hexdigest()
        if (report.get('workload') != t['workload'] or report.get('rank_count') != ranks
                or report.get('stages_sha256') != stage_digest
                or report.get('checks') != {'trace_workload_match': True, 'rank_mapping': True, 'communication_dependencies': True}):
            raise ValueError('verified template evidence mismatch')
    return t


def canonical_resources(resources):
    """Compare exact numeric requests, allowing equivalent decimal spellings."""
    return {role: (int(Decimal(str(req['instances']))), Decimal(req['gpu_per_instance']),
                   Decimal(req['cpu_cores_per_instance']),
                   Decimal(req['host_memory_per_instance']['value']),
                   req['host_memory_per_instance']['unit']) for role, req in resources.items()}


def bind_candidate(record, workload, templates, require_template):
    for path, t in templates:
        resources = {r['role']: r['requests'] for r in record['roles']}
        if t['required_gpu_type'] != record['required_gpu_type']:
            continue
        if t['workload'] != workload or canonical_resources(t['resources_by_role']) != canonical_resources(resources):
            continue
        return {'status': 'verified_template' if t['status'] == 'verified' else 'synthetic_template',
                'template_sha256': sha256(path), 'template_path': str(path),
                'rank_count': t['rank_count'], 'hardware_accuracy_validated': False}
    if require_template:
        raise ValueError('no_compatible_template')
    return {'status': 'unbound', 'reason': 'no compatible sourced AI template supplied; cluster statistics contain no instruction or collective trace'}


def import_jobs(data_dir, audit_dir, output, *, source_kind, memory_unit='GB',
                workload='bert', single_role='PyTorchWorker', gpu_counts=(2, 4, 8),
                limit=None, template_files=(), require_template=False):
    data_dir = Path(data_dir).resolve(); audit_dir = Path(audit_dir).resolve(); output = Path(output).resolve()
    if output.exists():
        raise ValueError('output directory exists')
    if source_kind not in {'pai_v2020_user_supplied', 'synthetic_fixture'} or memory_unit not in {'GB', 'GiB'}:
        raise ValueError('explicit source kind and memory unit required')
    if limit is not None:
        positive_int(limit, 'limit')
    gpu_counts = tuple(positive_int(g, 'gpu_filter') for g in gpu_counts)
    templates = [(Path(p).resolve(), validate_template(p)) for p in template_files]
    summary = json.loads((audit_dir/'summary.json').read_text())
    if summary.get('schema_version') != 1:
        raise ValueError('unsupported audit schema')
    paths = {key: data_dir/(key+'.csv') for key in ['pai_job_table', 'pai_task_table', 'pai_instance_table', 'pai_group_tag_table']}
    sources = {}
    for key, path in paths.items():
        digest = sha256(path)
        if digest != summary['sources'][key]['sha256']:
            raise ValueError('audit/source digest mismatch: '+key)
        sources[key] = {'path': str(path), 'sha256': digest}
    candidates = {}; reasons = Counter(); rows_read = 0; seen_jobs = set()
    for _, r in table(audit_dir/'structural_candidates.csv', CANDIDATE_COLUMNS, False):
        rows_read += 1
        if r['job_name'] in seen_jobs:
            raise ValueError('duplicate candidate job')
        seen_jobs.add(r['job_name'])
        if workload and r['workload'] != workload:
            reasons['workload_filter'] += 1; continue
        if single_role and r['roles'] != single_role:
            reasons['role_filter'] += 1; continue
        if gpu_counts and number(r['total_gpu'], 'candidate GPUs') not in gpu_counts:
            reasons['gpu_filter'] += 1; continue
        candidates[r['job_name']] = r
    if rows_read != summary['instance_audit']['structurally_verified_jobs']:
        raise ValueError('audit candidate count mismatch')
    ordered = sorted(candidates, key=lambda j: (number(candidates[j]['arrival'], 'arrival'), j))
    selected = ordered[:limit] if limit else ordered
    reasons['limit_excluded'] = len(ordered)-len(selected)
    selected = set(selected)
    jobs = {}; roles = {j: [] for j in selected}; instances = {j: [] for j in selected}; tags = {}
    for row_no, r in table(paths['pai_job_table'], JOB_COLUMNS, True):
        if r['job_name'] in selected:
            if r['job_name'] in jobs:
                raise ValueError('duplicate source job')
            jobs[r['job_name']] = (row_no, r)
    for row_no, r in table(paths['pai_task_table'], TASK_COLUMNS, True):
        if r['job_name'] in selected:
            roles[r['job_name']].append((row_no, r))
    ids = {candidates[j]['job_id'] for j in selected}
    for row_no, r in table(paths['pai_group_tag_table'], TAG_COLUMNS, True):
        if r['job_id'] in ids:
            if r['job_id'] in tags:
                raise ValueError('duplicate source tag')
            tags[r['job_id']] = (row_no, r)
    for row_no, r in table(paths['pai_instance_table'], INSTANCE_COLUMNS, True):
        if r['job_name'] in selected:
            instances[r['job_name']].append({'source_row': row_no, **r})
    records = []; labels = []; rejections = []
    for name in sorted(selected, key=lambda j: (number(candidates[j]['arrival'], 'arrival'), j)):
        try:
            c = candidates[name]
            if name not in jobs or not roles[name]:
                raise ValueError('missing_job_or_roles')
            job_row, j = jobs[name]
            if j['inst_id'] != c['job_id'] or number(j['start_time'], 'arrival') != number(c['arrival'], 'arrival'):
                raise ValueError('candidate_identity_or_arrival_mismatch')
            tag = tags.get(c['job_id'], (None, {}))[1]
            if any(tag.get(k, '') != c[k] for k in ['required_type', 'workload', 'group_id']):
                raise ValueError('candidate_tag_mismatch')
            record_roles = []; total = Decimal(0); total_instances = 0; role_names = set()
            for row_no, r in sorted(roles[name], key=lambda pair: pair[1]['task_name']):
                role = r['task_name']
                if role in role_names:
                    raise ValueError('duplicate_role')
                role_names.add(role)
                req = role_request(r, memory_unit)
                observed = [i for i in instances[name] if i['task_name'] == role]
                if len(observed) != req['instances'] or len({i['worker_name'] for i in observed}) != len(observed):
                    raise ValueError('instance_count_or_identity_mismatch')
                if any(i['job_id'] != c['job_id'] or not i['worker_name'] for i in observed):
                    raise ValueError('instance_job_identity_mismatch')
                total += Decimal(req['gpu_per_instance'])*req['instances']
                if Decimal(req['gpu_per_instance']) > 0:
                    total_instances += req['instances']
                record_roles.append({'role': role, 'source_row': row_no,
                    'raw_requests': {k: r[k] for k in ['inst_num', 'plan_gpu', 'plan_cpu', 'plan_mem']},
                    'requests': req, 'instances': [{'logical_index': i} for i in range(req['instances'])]})
            if any(i['task_name'] not in role_names for i in instances[name]):
                raise ValueError('unexpected_instance_role')
            if set(c['roles'].split(';')) != role_names or total != number(c['total_gpu'], 'total GPU') or total_instances != number(c['gpu_instances'], 'GPU instances'):
                raise ValueError('candidate_request_mismatch')
            if total <= 0:
                raise ValueError('non_gpu_job')
            record = {'schema_version': 2, 'id': 'job-'+hashlib.sha256(name.encode()).hexdigest()[:20],
                      'job_name': name, 'job_id': c['job_id'], 'source_job_row': job_row,
                      'tenant': 'tenant-'+hashlib.sha256(j['user'].encode()).hexdigest()[:12],
                      'arrival_s': str(number(j['start_time'], 'arrival')), 'arrival_semantics': 'job_submission',
                      'required_gpu_type': c['required_type'] or None,
                      'roles': record_roles, 'total_gpu_request': str(total)}
            record['template_binding'] = bind_candidate(record, c['workload'], templates, require_template)
            records.append(record)
            labels.append({'id': record['id'], 'scope': 'offline_evaluation_only',
                           'job': j, 'tasks': [{'source_row': n, **r} for n, r in roles[name]],
                           'observed_instances': instances[name], 'audit_candidate': c})
        except ValueError as e:
            reasons[str(e)] += 1; rejections.append({'job_name': name, 'reason': str(e)})
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage output and publish only after all source/schema checks complete.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        jsonl(stage/'records.jsonl', records); jsonl(stage/'labels.offline.jsonl', labels)
        dump(stage/'rejections.json', rejections)
        manifest = {'schema_version': 2, 'kind': 'job_structural_candidates', 'source_kind': source_kind,
            'sources': sources, 'audit': {k: sha256(audit_dir/k) for k in ['summary.json', 'structural_candidates.csv']},
            'implementation_sha256': sha256(__file__),
            'filters': {'workload': workload, 'single_role': single_role, 'gpu_counts': list(gpu_counts), 'limit': limit,
                        'order': 'numeric arrival_s then job_name; limit before raw validation; no backfill', 'require_template': require_template},
            'templates': [{'path': str(p), 'sha256': sha256(p)} for p, _ in templates],
            'units': {'arrival': 'seconds', 'GPU': 'plan_gpu/100 per instance; integral required, never rounded',
                      'CPU': 'plan_cpu/100 cores per instance', 'memory': memory_unit+' per instance'},
            'counts': {'candidate_rows': rows_read, 'filter_eligible': len(ordered), 'selected': len(selected),
                       'accepted': len(records), 'rejected': sum(reasons.values()), 'reasons': dict(reasons),
                       'binding_status': dict(Counter(r['template_binding']['status'] for r in records))},
            'selection_bias': 'offline structurally verified/completed cohort and workload/role/GPU filters; not a representative online arrival population',
            'boundary': 'logical instances are declared requests; observed identities, placement and outcomes are offline only; no production execution recovery or simulator compilation',
            'records_sha256': sha256(stage/'records.jsonl'), 'offline_labels_sha256': sha256(stage/'labels.offline.jsonl')}
        dump(stage/'manifest.json', manifest)
        stage.rename(output)
    return manifest
