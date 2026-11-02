"""Auditable PAI-table ingestion and explicit synthetic-template binding.
Observed durations are written only to offline labels, never used to size kernels.
"""
import csv
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path
import sqlite3
from .trace_catalog import sha256
from .scenario import normalize

TASK_COLUMNS=['job_name','task_name','inst_num','status','start_time','end_time','plan_cpu','plan_mem','plan_gpu','gpu_type']
JOB_COLUMNS=['job_name','inst_id','user','status','start_time','end_time']


def number(value,label):
    try:value=Decimal(str(value))
    except Exception as error:raise ValueError(f'invalid {label}') from error
    if not value.is_finite():raise ValueError(f'nonfinite {label}')
    return value


def table(path,columns,headerless):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f,fieldnames=columns if headerless else None)
        if not headerless and not set(columns).issubset(reader.fieldnames or []):raise ValueError(f'missing table columns: {path}')
        for row_index,row in enumerate(reader,1):
            if None in row or any(row.get(k) is None for k in columns):raise ValueError(f'wrong column count at row {row_index}')
            yield row_index,row


def import_pai(task_csv,output,source_kind,job_csv=None,headerless=False,limit=None,memory_unit="GB"):
    if memory_unit not in {'GB','GiB'}:raise ValueError('explicit memory unit must be GB or GiB')
    if source_kind not in {'pai_v2020_user_supplied','synthetic_fixture'}:raise ValueError('explicit source kind required')
    output=Path(output).resolve()
    if output.exists():raise ValueError('output directory exists; choose a new import directory')
    output.mkdir(parents=True)
    source={'task_csv':str(Path(task_csv).resolve()),'task_sha256':sha256(task_csv),'source_kind':source_kind,'authenticity_verified':False}
    if source_kind=='pai_v2020_user_supplied':
        source['authenticity_verified']=source['task_sha256']=='6954802b457305f8a9e480ef97c40060baee59649fd3adc62c5a1e048aa058de'
    index=None
    if job_csv:
        source.update(job_csv=str(Path(job_csv).resolve()),job_sha256=sha256(job_csv))
        if source_kind=='pai_v2020_user_supplied':
            source['authenticity_verified']=source['authenticity_verified'] and source['job_sha256']=='379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c'
        index=sqlite3.connect(output/'job_index.sqlite');index.execute('CREATE TABLE jobs (name TEXT PRIMARY KEY, arrival TEXT, tenant TEXT)')
        source['job_index_skipped_invalid_submission']=0
        for _,row in table(job_csv,JOB_COLUMNS,headerless):
            try:arrival=str(number(row['start_time'],'job start'))
            except ValueError:
                source['job_index_skipped_invalid_submission']+=1;continue
            name=row['job_name']
            prev=index.execute('SELECT arrival FROM jobs WHERE name=?',(name,)).fetchone()
            if prev and Decimal(prev[0])!=Decimal(arrival):raise ValueError('conflicting submission time for repeated job_name')
            index.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?)',(name,arrival,row['user']))
        index.commit()
    counts={'rows_read':0,'accepted':0,'rejected':0,'reasons':{}};rejections=[]
    try:
        with (output/'records.jsonl').open('w') as records,(output/'labels.offline.jsonl').open('w') as labels:
            for row_no,row in table(task_csv,TASK_COLUMNS,headerless):
                counts['rows_read']+=1
                try:
                    if row['status']!='Terminated':raise ValueError('nonterminated_selection')
                    start=number(row['start_time'],'task start');end=number(row['end_time'],'task end')
                    if end<start:raise ValueError('end_before_start')
                    instances=number(row['inst_num'],'instances');gpu=number(row['plan_gpu'],'GPU percent');cpu=number(row['plan_cpu'],'CPU percent');memory=number(row['plan_mem'],'memory GiB')
                    if instances<=0 or instances!=int(instances):raise ValueError('invalid_instances')
                    if gpu<=0:raise ValueError('non_gpu_task')
                    if cpu<0 or memory<0:raise ValueError('negative_request')
                    tenant='unknown';arrival=start;semantics='task_launch_not_job_submission'
                    if index:
                        joined=index.execute('SELECT arrival,tenant FROM jobs WHERE name=?',(row['job_name'],)).fetchone()
                        if not joined:raise ValueError('job_submission_missing')
                        arrival=Decimal(joined[0]);tenant=joined[1];semantics='job_submission'
                        if arrival>start:raise ValueError('submission_after_task_launch')
                    key=f"{row['job_name']}|{row['task_name']}|{row_no}"
                    record={'id':'task-'+hashlib.sha256(key.encode()).hexdigest()[:20],
                            'source_record_key':key,'source_row':row_no,'job_name':row['job_name'],'task_name':row['task_name'],
                            'tenant':'tenant-'+hashlib.sha256(tenant.encode()).hexdigest()[:12],
                            'arrival_s':str(arrival),'arrival_semantics':semantics,
                            'requests':{'instances':int(instances),'gpu_fraction_per_instance':str(gpu/100),'cpu_cores_per_instance':str(cpu/100),'host_memory_per_instance':{'value':str(memory),'unit':memory_unit}}}
                    records.write(json.dumps(record,ensure_ascii=False)+'\n')
                    labels.write(json.dumps({'id':record['id'],'task_start_s':str(start),'task_end_s':str(end),'observed_task_duration_s':str(end-start),'status':row['status'],'original_assigned_gpu_type':row['gpu_type'],'role':'offline_evaluation_only'})+'\n')
                    counts['accepted']+=1
                except ValueError as error:
                    reason=str(error);counts['rejected']+=1;counts['reasons'][reason]=counts['reasons'].get(reason,0)+1
                    rejections.append({'row':row_no,'reason':reason})
                if limit is not None and counts['accepted']>=limit:break
    finally:
        if index:index.close()
    manifest={'schema_version':1,'source':source,'counts':counts,'headerless':headerless,
              'selection':'terminated GPU tasks, source-order prefix if limited','limit':limit,
              'records_sha256':sha256(output/'records.jsonl'),'offline_labels_sha256':sha256(output/'labels.offline.jsonl'),
              'units':{'plan_gpu':'percent per instance; 50 -> 0.5 GPU','plan_cpu':'percent per instance; 600 -> 6 cores','plan_mem':memory_unit+' per instance (explicit byte convention)','arrival':'seconds'},
              'provenance_boundary':'cluster statistics only; no GPU instruction traces or communication sequence recovered'}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (output/'rejections.json').write_text(json.dumps(rejections,ensure_ascii=False,indent=2)+'\n')
    if not counts['accepted']:raise ValueError('no eligible records; inspect rejections.json')
    return manifest


def ceil_int(value):return int(value.to_integral_value(rounding=ROUND_CEILING))


def compile_records(import_dir,template_file,output,time_scale='1',limit=None):
    import_dir=Path(import_dir).resolve();template_file=Path(template_file).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('compiled scenario already exists')
    manifest=json.loads((import_dir/'manifest.json').read_text())
    if manifest.get('schema_version')!=1:raise ValueError('job-level candidates cannot use the legacy microbenchmark compiler; bind a sourced AI template first')
    if sha256(import_dir/'records.jsonl')!=manifest['records_sha256']:raise ValueError('record digest mismatch; reimport modified records')
    if sha256(import_dir/'labels.offline.jsonl')!=manifest['offline_labels_sha256']:raise ValueError('offline label digest mismatch; update import provenance before evaluation')
    template=json.loads(template_file.read_text());scale=number(time_scale,'time scale')
    if template.get('schema_version')!=1 or template.get('kind')!='synthetic_microbenchmark_template':raise ValueError('unsupported explicit template schema')
    if not isinstance(template.get('iterations'),int) or isinstance(template['iterations'],bool) or template['iterations']<=0:raise ValueError('positive template iteration count required')
    if scale<=0:raise ValueError('time_scale must be positive')
    records=[json.loads(line) for line in (import_dir/'records.jsonl').read_text().splitlines() if line]
    if limit is not None:records=records[:limit]
    if not records:raise ValueError('no records selected')
    base=json.loads(json.dumps(template['base_scenario']));base['cluster_config']=str((template_file.parent/base['cluster_config']).resolve())
    for value in base.get('traces',{}).values():value['path']=str((template_file.parent/value['path']).resolve())
    cluster=json.loads(Path(base['cluster_config']).read_text());gpu_nodes={g['id']:n['id'] for n in cluster['nodes'] for g in n['gpus']}
    base['jobs']=[];first=min(number(r['arrival_s'],'arrival') for r in records);mappings=[]
    for index,record in enumerate(records):
        req=record['requests'];instances=Decimal(req['instances']);requested=Decimal(req['gpu_fraction_per_instance'])*instances
        count=ceil_int(requested)
        catalog=template['groups_by_gpu_count'].get(str(count))
        if not catalog:raise ValueError(f'no explicit template for {count} GPUs; no silent clipping or fabricated trace shape')
        group=catalog[index%len(catalog)];cpu=ceil_int(Decimal(req['cpu_cores_per_instance'])*instances/count)
        mem=req['host_memory_per_instance']; factor=(1<<30) if mem['unit']=='GiB' else 1000000000
        ram=ceil_int(Decimal(mem['value'])*instances*factor/count)
        arrival=template.get('arrival_offset_ps',1000000000)+ceil_int((Decimal(record['arrival_s'])-first)*scale*Decimal(10)**12)
        lease={'gpu_group':group,'cpu_cores_per_gpu':cpu,'ram_bytes_per_gpu':ram,'vram_bytes_per_gpu':template['resident_vram_bytes_per_gpu']}
        stages=[];deps=[]
        for iteration in range(template['iterations']):
            compute=f'compute-{iteration}'
            stages.append({'id':compute,'kind':'gpu','trace':template['trace_binding'],'gpu_groups':[group],
                           'cpu_cores_per_gpu':0,'ram_bytes_per_gpu':0,'vram_bytes_per_gpu':template['execution_vram_bytes_per_gpu'],
                           'depends_on':deps,'input_stages':deps if iteration else []})
            # Synthetic per-rank round trips, explicitly not AllReduce or recovered production traffic.
            deps=[]
            for rank,gpu in enumerate(group):
                outbound=f'out-{iteration}-{rank}';incoming=f'in-{iteration}-{rank}'
                stages.append({'id':outbound,'kind':'network','src_stage':compute,'src_rank':rank,'dst':'host','bytes':template['synthetic_message_bytes'],'depends_on':[compute]})
                stages.append({'id':incoming,'kind':'network','src':'host','dst':gpu_nodes[gpu],'bytes':template['synthetic_message_bytes'],'depends_on':[outbound]})
                deps.append(incoming)
        # All network tails remain stages of the job and keep its lease alive.
        job={'id':record['id'],'tenant':record['tenant'],'arrival_ps':arrival,'lease':lease,'stages':stages,
             'source':{'record_key':record['source_record_key'],'source_row':record['source_row'],'template_mapping':'explicit_microbenchmark_proxy'}}
        base['jobs'].append(job);mappings.append({'id':job['id'],'requested_gpu_fraction_total':str(requested),'exclusive_gpu_count':count,'group':group})
    base['provenance']={'source_kind':manifest['source']['source_kind'],'records_sha256':manifest['records_sha256'],'offline_labels_sha256':manifest['offline_labels_sha256'],
                        'template_sha256':sha256(template_file),'time_scale':str(scale),'arrival_origin_s':str(first),
                        'gpu_rounding':'ceil total request; fixed template rank count','cpu_ram_rounding':'ceil per rank',
                        'duration_labels_used_for_simulation':False,'communication':'explicit synthetic round trips; not production AllReduce',
                        'mapping':mappings,'import_manifest':str(import_dir/'manifest.json')}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(base,ensure_ascii=False,indent=2)+'\n')
    try:normalize(output)
    except Exception:
        output.unlink();raise
    return base
