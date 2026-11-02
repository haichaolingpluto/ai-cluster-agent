#!/usr/bin/env python3
"""Read-only source audit. Historical labels never become scheduler observations.

Creates a new output directory, an offline SQLite index, summary JSON and
traceable candidate CSVs. A candidate is structural evidence, not proof of
synchronous training, gang semantics, communication stalls, or causality.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics


TABLES = {
    'job': ('pai_job_table', ['job_name','job_id','user','status','arrival','end'], [4,5]),
    'task': ('pai_task_table', ['job_name','role','instances','status','start','end','cpu','memory','gpu','assigned_type'], [2,4,5,6,7,8]),
    'tag': ('pai_group_tag_table', ['job_id','user','required_type','group_id','workload'], []),
    'machine': ('pai_machine_spec', ['machine','gpu_type','cpu','memory','gpus'], [2,3,4]),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def quantiles(values):
    values = sorted(values)
    if not values:
        return {'n': 0}
    def q(p):
        position = (len(values)-1)*p
        lower = math.floor(position)
        return values[lower] + (values[math.ceil(position)]-values[lower])*(position-lower)
    return {'n':len(values), 'min':values[0], 'p50':q(.5), 'p95':q(.95),
            'p99':q(.99), 'max':values[-1], 'mean':statistics.fmean(values)}


def write_csv(path, columns, rows):
    with path.open('w', newline='') as f:
        writer=csv.writer(f); writer.writerow(columns); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1]/'data/cluster-trace-gpu-v2020')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args(); data=args.data.resolve(); out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest=json.loads((data/'download-manifest.json').read_text())
    expected={Path(item['csv']).name:item['csv_sha256'] for item in manifest['tables'] if item.get('verified')}
    report={'schema_version':1,'scope':'offline structural audit, not simulator evaluation',
            'sources':{},'quality':{},'counts':{},'funnel':{},'distributions':{},
            'limitations':['No verified synchronous training or gang semantics',
                           'No phase-level communication or GPU-release causal evidence',
                           'Historical timing/status selection must not leak into an online policy']}
    for name in [entry[0] for entry in TABLES.values()]+['pai_instance_table']:
        path=data/(name+'.csv'); digest=sha(path)
        if expected.get(path.name)!=digest:
            raise ValueError(f'Missing or mismatching verified source hash: {path}')
        report['sources'][name]={'bytes':path.stat().st_size,'sha256':digest}
    print('All five source hashes verified',flush=True)
    db=sqlite3.connect(out/'audit.offline.sqlite')
    db.execute('PRAGMA journal_mode=OFF'); db.execute('PRAGMA synchronous=OFF')
    db.execute('PRAGMA temp_store=MEMORY')
    for table,(filename,columns,numeric) in TABLES.items():
        definitions=','.join(f'"{c}" '+('REAL' if i in numeric else 'TEXT') for i,c in enumerate(columns))
        db.execute(f'CREATE TABLE {table}(source_row INTEGER,{definitions})')
        quality=collections.Counter(); examples=[]; batch=[]
        with (data/(filename+'.csv')).open(newline='') as f:
            for lineno,row in enumerate(csv.reader(f),1):
                quality['source_rows']+=1
                if len(row)!=len(columns):
                    quality['wrong_column_count']+=1
                    if len(examples)<5: examples.append(lineno)
                    continue
                for i in numeric:
                    old=row[i]; row[i]=number(old)
                    if row[i] is None: quality['missing_or_nonfinite_'+columns[i]]+=1
                batch.append([lineno]+row)
                if len(batch)>=10000:
                    db.executemany(f'INSERT INTO {table} VALUES ({",".join("?" for _ in batch[0])})',batch); batch=[]
            if batch: db.executemany(f'INSERT INTO {table} VALUES ({",".join("?" for _ in batch[0])})',batch)
        db.commit(); report['quality'][table]={**quality,'malformed_examples':examples}
        print(f'Loaded {table}: {quality["source_rows"]}',flush=True)
    for table,key in [('job','job_name'),('job','job_id'),('task','job_name'),('tag','job_id'),('machine','machine')]:
        db.execute(f'CREATE INDEX idx_{table}_{key} ON {table}({key})')
    def scalar(sql): return db.execute(sql).fetchone()[0]
    def distribution(sql): return [dict(zip([v[0] for v in cur.description],row)) for cur in [db.execute(sql)] for row in cur]
    report['counts']={
        'job_rows':scalar('SELECT COUNT(*) FROM job'),
        'distinct_job_names':scalar('SELECT COUNT(DISTINCT job_name) FROM job'),
        'task_rows':scalar('SELECT COUNT(*) FROM task'),
        'task_job_names':scalar('SELECT COUNT(DISTINCT job_name) FROM task'),
        'orphan_task_rows':scalar('SELECT COUNT(*) FROM task t WHERE NOT EXISTS (SELECT 1 FROM job j WHERE j.job_name=t.job_name)'),
        'duplicate_job_name_groups':scalar('SELECT COUNT(*) FROM (SELECT job_name FROM job GROUP BY job_name HAVING COUNT(*)>1)'),
        'duplicate_job_id_groups':scalar('SELECT COUNT(*) FROM (SELECT job_id FROM job GROUP BY job_id HAVING COUNT(*)>1)'),
        'duplicate_task_key_groups':scalar('SELECT COUNT(*) FROM (SELECT job_name,role FROM task GROUP BY job_name,role HAVING COUNT(*)>1)'),
        'duplicate_tag_id_groups':scalar('SELECT COUNT(*) FROM (SELECT job_id FROM tag GROUP BY job_id HAVING COUNT(*)>1)'),
        'duplicate_machine_groups':scalar('SELECT COUNT(*) FROM (SELECT machine FROM machine GROUP BY machine HAVING COUNT(*)>1)'),
        'gpu_task_rows':scalar('SELECT COUNT(*) FROM task WHERE instances>0 AND gpu>0'),
        'fractional_gpu_task_rows':scalar('SELECT COUNT(*) FROM task WHERE instances>0 AND gpu>0 AND gpu/100!=CAST(gpu/100 AS INTEGER)'),
        'multi_instance_integer_gpu_task_rows':scalar('SELECT COUNT(*) FROM task WHERE instances>=2 AND instances=CAST(instances AS INTEGER) AND gpu>=100 AND gpu/100=CAST(gpu/100 AS INTEGER)'),
    }
    report['distributions']['job_status']=distribution('SELECT status,COUNT(*) n FROM job GROUP BY status ORDER BY n DESC')
    report['distributions']['task_status']=distribution('SELECT status,COUNT(*) n FROM task GROUP BY status ORDER BY n DESC')
    report['distributions']['task_roles']=distribution('SELECT role,COUNT(*) n FROM task GROUP BY role ORDER BY n DESC')
    report['distributions']['machine_types']=distribution('SELECT gpu_type,COUNT(*) machines,SUM(gpus) gpu_capacity FROM machine GROUP BY gpu_type ORDER BY machines DESC')
    db.executescript('''
    CREATE TABLE j_unique AS SELECT * FROM job GROUP BY job_name HAVING COUNT(*)=1;
    CREATE UNIQUE INDEX j_unique_name ON j_unique(job_name);
    CREATE TABLE tag_unique AS SELECT * FROM tag GROUP BY job_id HAVING COUNT(*)=1;
    CREATE INDEX tag_unique_id ON tag_unique(job_id);
    CREATE TABLE task_agg AS
    SELECT job_name, COUNT(*) task_rows, COUNT(DISTINCT role) distinct_roles,
      SUM(CASE WHEN status!='Terminated' THEN 1 ELSE 0 END) nonterminated,
      SUM(CASE WHEN instances IS NULL OR instances<=0 OR instances!=CAST(instances AS INTEGER)
        OR gpu IS NULL OR gpu<0 OR cpu IS NULL OR cpu<0 OR memory IS NULL OR memory<0 THEN 1 ELSE 0 END) invalid_request,
      SUM(CASE WHEN start IS NULL OR end IS NULL OR start<0 OR end<start THEN 1 ELSE 0 END) invalid_time,
      MIN(start) first_launch,MAX(end) last_finish,
      SUM(CASE WHEN gpu>0 THEN 1 ELSE 0 END) gpu_roles,
      SUM(CASE WHEN gpu>0 THEN instances ELSE 0 END) gpu_instances,
      SUM(CASE WHEN gpu>0 THEN instances*gpu/100 ELSE 0 END) total_gpu,
      SUM(CASE WHEN gpu>0 AND gpu/100!=CAST(gpu/100 AS INTEGER) THEN 1 ELSE 0 END) fractional_roles,
      MAX(gpu) max_gpu_percent,
      GROUP_CONCAT(role,';') roles
    FROM task GROUP BY job_name;
    CREATE INDEX task_agg_name ON task_agg(job_name);
    CREATE TABLE cohort AS SELECT j.*,a.task_rows,a.distinct_roles,a.nonterminated,a.invalid_request,
      a.invalid_time,a.first_launch,a.last_finish,a.gpu_roles,a.gpu_instances,a.total_gpu,
      a.fractional_roles,a.max_gpu_percent,a.roles,
      g.required_type,g.workload,g.group_id,
      a.first_launch-j.arrival historical_wait_s
    FROM j_unique j JOIN task_agg a USING(job_name) LEFT JOIN tag_unique g ON j.job_id=g.job_id;
    ''')
    stages=[
        ('joined_unique_jobs','1'),
        ('valid_submission','arrival IS NOT NULL AND arrival>=0'),
        ('completed_job','status="Terminated" AND end IS NOT NULL AND end>=arrival'),
        ('completed_unique_tasks','nonterminated=0 AND task_rows=distinct_roles'),
        ('complete_resource_requests','invalid_request=0'),
        ('consistent_lifetimes','invalid_time=0 AND first_launch>=arrival AND last_finish<=end'),
        ('integer_gpu_requests','total_gpu>0 AND fractional_roles=0'),
        ('multi_instance','gpu_instances>=2'),
        ('one_gpu_per_instance','max_gpu_percent=100'),
        ('two_to_sixteen_gpus','total_gpu BETWEEN 2 AND 16'),
    ]
    where=[]
    for label,condition in stages:
        where.append(condition); report['funnel'][label]=scalar('SELECT COUNT(*) FROM cohort WHERE '+' AND '.join(where))
    condition=' AND '.join(where)
    db.execute('CREATE TABLE candidate AS SELECT * FROM cohort WHERE '+condition)
    db.execute('CREATE UNIQUE INDEX candidate_job ON candidate(job_name)');db.commit()
    report['distributions']['candidate_gpu_count']=distribution('SELECT total_gpu,COUNT(*) n FROM candidate GROUP BY total_gpu ORDER BY total_gpu')
    report['distributions']['candidate_roles']=distribution('SELECT roles,COUNT(*) n FROM candidate GROUP BY roles ORDER BY n DESC')
    report['distributions']['candidate_workload']=distribution("SELECT COALESCE(NULLIF(workload,''),'(missing)') workload,COUNT(*) n FROM candidate GROUP BY 1 ORDER BY n DESC")
    report['distributions']['candidate_required_type']=distribution("SELECT COALESCE(NULLIF(required_type,''),'(unspecified_or_unmatched)') required_type,COUNT(*) n FROM candidate GROUP BY 1 ORDER BY n DESC")
    report['counts']['candidate_missing_tag_join']=scalar('SELECT COUNT(*) FROM candidate WHERE required_type IS NULL')
    report['counts']['candidate_with_nonempty_workload']=scalar("SELECT COUNT(*) FROM candidate WHERE workload IS NOT NULL AND workload!=''")
    report['counts']['candidate_multi_task_jobs']=scalar('SELECT COUNT(*) FROM candidate WHERE task_rows>1')
    waits=[r[0] for r in db.execute('SELECT historical_wait_s FROM candidate')]
    report['candidate_wait_s']=quantiles(waits)
    report['counts']['candidate_wait_positive']=sum(x>0 for x in waits)
    report['counts']['candidate_wait_above_60s']=sum(x>60 for x in waits)
    arrivals=[r[0] for r in db.execute('SELECT arrival FROM candidate ORDER BY arrival')]
    report['candidate_arrival_gaps_s']=quantiles([b-a for a,b in zip(arrivals,arrivals[1:])])
    report['candidate_arrival_bounds_s']=[min(arrivals),max(arrivals)] if arrivals else []
    hourly=collections.Counter(int(t//3600) for t in arrivals)
    report['candidate_hourly_counts_including_empty']=quantiles([hourly.get(i,0) for i in range(min(hourly),max(hourly)+1)]) if hourly else {'n':0}
    report['distributions']['candidate_pseudo_day']=distribution('SELECT CAST(arrival/86400 AS INTEGER) anonymized_day,COUNT(*) n FROM candidate GROUP BY 1 ORDER BY 1')
    print('Structural candidate jobs:',report['funnel']['two_to_sixteen_gpus'],flush=True)
    machines={r[0]:(r[1],r[4]) for r in db.execute('SELECT machine,gpu_type,cpu,memory,gpus FROM machine')}
    candidate_info={r[0]:r[1:] for r in db.execute('SELECT job_name,arrival,end,total_gpu,job_id FROM candidate')}
    roles={}; roles_by_job=collections.defaultdict(list)
    for job,role,n,gpu in db.execute('SELECT t.job_name,t.role,t.instances,t.gpu FROM task t JOIN candidate c USING(job_name)'):
        roles[(job,role)]=(int(n),gpu)
        roles_by_job[job].append(role)
    instance_stats={j:{'workers':{},'role_counts':collections.Counter(),'machines':set(),'machine_counts':collections.Counter(),'starts':[], 'ends':[],
                       'issues':collections.Counter(),'rows':0,'gpu_rows':0} for j in candidate_info}
    ic=collections.Counter()
    with (data/'pai_instance_table.csv').open(newline='') as f:
        for rowno,row in enumerate(csv.reader(f),1):
            ic['rows']+=1
            if len(row)!=9: ic['malformed_rows']+=1;continue
            j,role,inst,worker,jid,status,start,end,machine = row
            if j not in candidate_info:continue
            ic['candidate_rows']+=1
            s=instance_stats[j];s['rows']+=1
            if (j,role) not in roles:s['issues']['unexpected_role']+=1;continue
            _,gpu=roles[(j,role)]
            key=(role,worker)
            if not worker:s['issues']['missing_worker']+=1
            if key in s['workers']:s['issues']['duplicate_worker']+=1;continue
            s['workers'][key]=inst;s['role_counts'][role]+=1
            if jid!=candidate_info[j][3]:s['issues']['job_id_mismatch']+=1
            if status!='Terminated':s['issues']['nonterminated_instance']+=1
            st,en=number(start),number(end)
            if st is None or en is None or st<candidate_info[j][0] or en<st or en>candidate_info[j][1]:
                s['issues']['invalid_instance_lifetime']+=1
            if machine not in machines:s['issues']['unknown_machine']+=1
            if gpu>0:
                s['gpu_rows']+=1;s['machines'].add(machine);s['machine_counts'][machine]+=gpu/100
                if machine in machines and (machines[machine][1] is None or machines[machine][1]<gpu/100):
                    s['issues']['per_instance_gpu_exceeds_machine']+=1
                if st is not None and en is not None and en>=st:
                    s['starts'].append(st);s['ends'].append(en)
    issues=collections.Counter(); placements=collections.Counter(); spreads=[]; verified=[]; audit_rows=[]
    first_lags=[];all_lags=[]
    for j,s in instance_stats.items():
        for role in roles_by_job[j]:
            if s['role_counts'][role]!=roles[(j,role)][0]:s['issues']['declared_observed_instance_count_mismatch']+=1
        spread=max(s['starts'])-min(s['starts']) if s['starts'] else None
        overlap=min(s['ends'])-max(s['starts']) if s['starts'] else None
        if overlap is None or overlap<=0:s['issues']['no_positive_common_gpu_lifetime']+=1
        if overlap is not None and overlap>0:
            for machine,demand in s['machine_counts'].items():
                if machine in machines and machines[machine][1] is not None and demand>machines[machine][1]:
                    s['issues']['overlapping_job_gpu_demand_exceeds_host_capacity']+=1
        for issue in s['issues']:issues[issue]+=1
        ok=not s['issues']
        if ok:
            verified.append(j);placements[str(len(s['machines']))]+=1;spreads.append(spread)
            first_lags.append(min(s['starts'])-candidate_info[j][0])
            all_lags.append(max(s['starts'])-candidate_info[j][0])
        audit_rows.append((j,s['rows'],s['gpu_rows'],len(s['machines']),spread,overlap,int(ok),';'.join(sorted(s['issues']))))
    report['instance_audit']={'global_counts':dict(ic),'candidate_jobs_with_issue':dict(issues),
        'structurally_verified_jobs':len(verified),'verified_distinct_machine_counts':dict(placements),
        'verified_launch_spread_s':quantiles(spreads),
        'verified_first_gpu_instance_launch_lag_s':quantiles(first_lags),
        'verified_all_gpu_instances_launch_lag_s':quantiles(all_lags),
        'verified_launch_spread_thresholds':{str(t):sum(x<=t for x in spreads) for t in [0,1,5,30,60]},
        'note':'Overlapping lifetimes and distributed placement do not establish synchronous collectives.'}
    write_csv(out/'instance_checks.offline.csv',
        ['job_name','instance_rows','gpu_instance_rows','distinct_gpu_machines','launch_spread_s','common_overlap_s','structural_pass','issues'],audit_rows)
    db.execute('CREATE TABLE verified(job_name TEXT PRIMARY KEY)')
    db.executemany('INSERT INTO verified VALUES (?)',[(j,) for j in verified]);db.commit()
    report['distributions']['verified_workload']=distribution("SELECT COALESCE(NULLIF(workload,''),'(missing)') workload,COUNT(*) n FROM candidate JOIN verified USING(job_name) GROUP BY 1 ORDER BY n DESC")
    report['distributions']['verified_required_type']=distribution("SELECT COALESCE(NULLIF(required_type,''),'(unspecified_or_unmatched)') required_type,COUNT(*) n FROM candidate JOIN verified USING(job_name) GROUP BY 1 ORDER BY n DESC")
    report['distributions']['verified_gpu_count']=distribution('SELECT total_gpu,COUNT(*) n FROM candidate JOIN verified USING(job_name) GROUP BY 1 ORDER BY 1')
    columns=['job_name','job_id','arrival','total_gpu','gpu_instances','roles','required_type','workload','group_id']
    cur=db.execute('SELECT '+','.join(columns)+' FROM candidate JOIN verified USING(job_name) ORDER BY arrival,job_name')
    write_csv(out/'structural_candidates.csv',columns,cur)
    # Historical waiting and durations remain in separately named offline evidence.
    cols=['job_name','arrival','first_launch','last_finish','end','historical_wait_s','total_gpu','roles']
    write_csv(out/'candidate_labels.offline.csv',cols,db.execute('SELECT '+','.join(cols)+' FROM candidate ORDER BY arrival,job_name'))
    checks={
        'job_rows_accounted':report['counts']['job_rows']==report['quality']['job']['source_rows']-report['quality']['job'].get('wrong_column_count',0),
        'task_rows_accounted':report['counts']['task_rows']==report['quality']['task']['source_rows']-report['quality']['task'].get('wrong_column_count',0),
        'monotone_funnel':all(a>=b for a,b in zip(report['funnel'].values(),list(report['funnel'].values())[1:])),
        'verified_within_candidate':len(verified)<=report['funnel']['two_to_sixteen_gpus'],
        'placement_totals':sum(placements.values())==len(verified),
        'workload_totals':sum(r['n'] for r in report['distributions']['verified_workload'])==len(verified),
    }
    if not all(checks.values()):raise AssertionError(checks)
    report['reconciliation_checks']=checks
    report['script_sha256']=sha(Path(__file__))
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'funnel':report['funnel'],'instance_audit':report['instance_audit'],'checks':checks},ensure_ascii=False,indent=2),flush=True)
    db.close()


if __name__=='__main__':
    main()
