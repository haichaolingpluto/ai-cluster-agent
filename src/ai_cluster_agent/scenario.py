"""Strict DAG/resource preflight and normalization. Never estimates GPU time."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
from .cli import load_config
from .trace_catalog import inspect_commandlist,model_binary_version

MAX_TIME = (1 << 63) - 1
ID = re.compile(r'^[A-Za-z0-9_.-]+$')


def integer(value, label, minimum=0, maximum=MAX_TIME):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f'{label}: integer in {minimum}..{maximum} required')
    return value


def fields(value, allowed, required, label):
    if not isinstance(value, dict): raise ValueError(f'{label}: object required')
    extra=set(value)-set(allowed); missing=set(required)-set(value)
    if extra or missing: raise ValueError(f'{label}: unknown fields {sorted(extra)}, missing {sorted(missing)}')


def ident(value, label):
    if not isinstance(value,str) or not ID.fullmatch(value): raise ValueError(f'{label}: invalid identifier')
    return value


def gib(value):
    amount=Decimal(str(value))*(1<<30)
    if amount != int(amount): raise ValueError('GiB must represent an integer number of bytes')
    return integer(int(amount),'memory bytes',1)


def normalize(path, cluster_config_override=None):
    path=Path(path).resolve(); raw=json.loads(path.read_text())
    fields(raw,{'schema_version','cluster_config','scheduler','time_limit_ps','hosts','node_overrides','gpu_memory_limits','network','traces','jobs','provenance'}, {'schema_version','cluster_config','network','jobs'},'scenario')
    if raw['schema_version']!=1: raise ValueError('unsupported scenario schema')
    if not isinstance(raw['cluster_config'],str) or not raw['cluster_config']:raise ValueError('cluster_config path required')
    cfg_path=Path(cluster_config_override).resolve() if cluster_config_override else (path.parent/raw['cluster_config']).resolve(); cluster=load_config(cfg_path)
    scheduler=raw.get('scheduler','fcfs_feasible')
    if scheduler!='fcfs_feasible': raise ValueError('only fcfs_feasible baseline is implemented')
    limit=integer(raw.get('time_limit_ps',1_000_000_000_000),'time_limit_ps',1)
    nodes={}; gpus={}
    for node in cluster['nodes']:
        node_id=ident(node['id'],'node id')
        nodes[node_id]={'id':node_id,'cpu_cores':integer(node['cpu_cores'],'cpu_cores',1),'ram_bytes':gib(node['ram_gib'])}
        for gpu in node['gpus']:
            gpus[gpu['id']]={'id':gpu['id'],'node':node_id,'memory_bytes':gib(gpu['memory_gib']),'profile':gpu['profile']}
    hosts=raw.get('hosts',[{'id':'host','cpu_cores':4,'ram_bytes':16777216}])
    if not isinstance(hosts,list): raise ValueError('hosts must be an array')
    for host in hosts:
        fields(host,{'id','cpu_cores','ram_bytes'},{'id','cpu_cores','ram_bytes'},'host')
        node_id=ident(host['id'],'host id')
        if node_id in nodes or node_id in gpus: raise ValueError('duplicate host id')
        nodes[node_id]={'id':node_id,'cpu_cores':integer(host['cpu_cores'],'host cores',1),'ram_bytes':integer(host['ram_bytes'],'host RAM',1)}
    if not isinstance(raw.get('node_overrides',{}),dict) or not isinstance(raw.get('gpu_memory_limits',{}),dict): raise ValueError('resource overrides must be objects')
    for node_id,override in raw.get('node_overrides',{}).items():
        if node_id not in nodes: raise ValueError(f'unknown node override {node_id}')
        fields(override,{'cpu_cores','ram_bytes'},set(),'node override')
        for key,value in override.items(): nodes[node_id][key]=integer(value,key,1)
    for gpu_id,value in raw.get('gpu_memory_limits',{}).items():
        if gpu_id not in gpus: raise ValueError(f'unknown GPU memory limit {gpu_id}')
        gpus[gpu_id]['memory_bytes']=integer(value,'GPU admission memory limit',1,gpus[gpu_id]['memory_bytes'])
    network=raw['network'];fields(network,{'transport','links'},{'transport','links'},'network')
    if network['transport']!='tcp': raise ValueError('runtime implements TCP only')
    if not isinstance(network['links'],list): raise ValueError('links must be an array')
    adjacency={n:set() for n in nodes};links=[];pairs=set()
    for link in network['links']:
        fields(link,{'src','dst','rate_bps','delay_ps'},{'src','dst','rate_bps','delay_ps'},'link')
        src,dst=link['src'],link['dst']
        if src not in nodes or dst not in nodes or src==dst: raise ValueError('unknown or self link')
        pair=tuple(sorted([src,dst]))
        if pair in pairs: raise ValueError('duplicate physical link')
        pairs.add(pair);adjacency[src].add(dst);adjacency[dst].add(src)
        links.append(dict(link,rate_bps=integer(link['rate_bps'],'rate_bps',1),delay_ps=integer(link['delay_ps'],'delay_ps')))
    if len(links)>64516: raise ValueError('too many IPv4 subnets')
    def reachable(src,dst):
        seen={src}; stack=[src]
        while stack:
            for n in adjacency[stack.pop()]-seen:seen.add(n);stack.append(n)
        return dst in seen
    traces={}
    if not isinstance(raw.get('traces',{}),dict):raise ValueError('traces must be an object')
    for name,value in raw.get('traces',{}).items():
        ident(name,'trace name'); fields(value,{'path','profiles','portability_experiment'},{'path','profiles'},'trace binding')
        if not isinstance(value['path'],str) or not value['path']:raise ValueError('trace path required')
        if not isinstance(value['profiles'],list) or not value['profiles'] or any(not isinstance(p,str) or p not in cluster['gpu_profiles'] for p in value['profiles']): raise ValueError('trace binding needs known compatible profiles')
        trace=(path.parent/value['path']).resolve()
        inspected=inspect_commandlist(trace)
        portability=value.get('portability_experiment',False)
        if not isinstance(portability,bool):raise ValueError('portability_experiment must be boolean')
        model_versions={p:model_binary_version(cluster['gpu_profiles'][p]['gpu_config']) for p in value['profiles']}
        mismatches={p:v for p,v in model_versions.items() if any(b!=v for b in inspected['binary_versions'])}
        if mismatches and not portability:raise ValueError('native trace/profile mismatch: explicitly mark portability_experiment or provide matching trace')
        traces[name]={'commandlist':str(trace),'kernel_files':[k['path'] for k in inspected['kernels']],
                      'declared_profiles':value['profiles'],'inspection':inspected,
                      'validation_mode':'cross_isa_portability' if mismatches else 'architecture_tag_aligned',
                      'model_binary_versions':model_versions,'hardware_accuracy_validated':False}
    jobs=[];job_ids=set();used_gpus=set()
    if not isinstance(raw['jobs'],list) or not raw['jobs']: raise ValueError('jobs must be a nonempty array')
    count=0
    for job in raw['jobs']:
        fields(job,{'id','tenant','arrival_ps','deadline_ps','stages','lease','source'},{'id','arrival_ps','stages'},'job')
        jid=ident(job['id'],'job id')
        if jid in job_ids: raise ValueError('duplicate job id')
        job_ids.add(jid);arrival=integer(job['arrival_ps'],'arrival_ps',0,limit-1)
        if not isinstance(job['stages'],list) or not job['stages']: raise ValueError('job needs stages')
        lease=None
        if 'lease' in job:
            l=job['lease'];fields(l,{'gpu_group','cpu_cores_per_gpu','ram_bytes_per_gpu','vram_bytes_per_gpu'},{'gpu_group','vram_bytes_per_gpu'},'job lease')
            group=l['gpu_group']
            if not isinstance(group,list) or not group or any(not isinstance(g,str) or g not in gpus for g in group) or len(group)!=len(set(group)):raise ValueError('lease needs unique known GPUs')
            if len({gpus[g]['profile'] for g in group})!=1:raise ValueError('mixed-profile lease is not yet validated')
            lease={'gpu_group':group,'cpu_cores_per_gpu':integer(l.get('cpu_cores_per_gpu',0),'lease CPU'),
                   'ram_bytes_per_gpu':integer(l.get('ram_bytes_per_gpu',0),'lease RAM'),
                   'vram_bytes_per_gpu':integer(l['vram_bytes_per_gpu'],'lease VRAM',1)}
            if any(lease['vram_bytes_per_gpu']>gpus[g]['memory_bytes'] for g in group):raise ValueError('lease exceeds VRAM capacity')
            counts=Counter(gpus[g]['node'] for g in group)
            lease_hosts={node:{'cpu':lease['cpu_cores_per_gpu']*count,'ram':lease['ram_bytes_per_gpu']*count} for node,count in counts.items()}
            if any(v['cpu']>nodes[n]['cpu_cores'] or v['ram']>nodes[n]['ram_bytes'] for n,v in lease_hosts.items()):raise ValueError('lease exceeds host capacity')
        else:lease_hosts={}
        stages=[];by_id={}
        for st in job['stages']:
            if not isinstance(st,dict):raise ValueError('stage must be an object')
            sid=ident(st.get('id'),'stage id');kind=st.get('kind')
            common={'id','kind','depends_on'}
            allowed={'cpu':common|{'node','duration_ps','cpu_cores','ram_bytes'},
                     'gpu':common|{'trace','gpu_groups','cpu_cores_per_gpu','ram_bytes_per_gpu','vram_bytes_per_gpu','input_stages'},
                     'network':common|{'src','src_stage','src_rank','dst','bytes','cpu_cores','ram_bytes'}}
            if kind not in allowed: raise ValueError('unsupported stage kind')
            required=common-{'depends_on'}
            required|={'cpu':{'node','duration_ps','cpu_cores'},'gpu':{'trace','gpu_groups','vram_bytes_per_gpu'},'network':{'dst','bytes'}}[kind]
            fields(st,allowed[kind],required,'stage')
            if sid in by_id: raise ValueError('duplicate stage id')
            deps=st.get('depends_on',[])
            if not isinstance(deps,list) or any(not isinstance(d,str) for d in deps) or len(deps)!=len(set(deps)):
                raise ValueError('depends_on must contain unique IDs')
            s={'id':sid,'kind':kind,'depends_on':deps}
            if kind=='cpu':
                if st['node'] not in nodes: raise ValueError('unknown CPU node')
                s.update(node=st['node'],duration_ps=integer(st['duration_ps'],'duration_ps'),cpu_cores=integer(st['cpu_cores'],'cpu_cores',1),ram_bytes=integer(st.get('ram_bytes',0),'ram_bytes'))
                resident=lease_hosts.get(s['node'],{'cpu':0,'ram':0})
                if s['cpu_cores']+resident['cpu']>nodes[s['node']]['cpu_cores'] or s['ram_bytes']+resident['ram']>nodes[s['node']]['ram_bytes']:
                    raise ValueError('CPU stage exceeds node capacity')
            elif kind=='gpu':
                if st['trace'] not in traces: raise ValueError('unknown GPU trace binding')
                groups=st['gpu_groups']
                if not isinstance(groups,list) or not groups: raise ValueError('gpu_groups must be nonempty')
                s.update(trace=traces[st['trace']]['commandlist'],cpu_cores_per_gpu=integer(st.get('cpu_cores_per_gpu',1),'GPU host CPU'),ram_bytes_per_gpu=integer(st.get('ram_bytes_per_gpu',0),'GPU host RAM'),vram_bytes_per_gpu=integer(st['vram_bytes_per_gpu'],'VRAM',1),gpu_groups=groups,input_stages=st.get('input_stages',[]))
                if not isinstance(s['input_stages'],list) or any(not isinstance(i,str) for i in s['input_stages']) or len(s['input_stages'])!=len(set(s['input_stages'])): raise ValueError('invalid input_stages')
                if lease and any(group!=lease['gpu_group'] for group in groups):raise ValueError('GPU stage must use its fixed job lease group')
                if lease and s['vram_bytes_per_gpu']>lease['vram_bytes_per_gpu']:raise ValueError('GPU stage VRAM exceeds persistent lease coverage')
                for group in groups:
                    if not isinstance(group,list) or not group or any(not isinstance(g,str) or g not in gpus for g in group) or len(group)!=len(set(group)):
                        raise ValueError('GPU group must contain unique known GPUs')
                    if len({gpus[g]['profile'] for g in group})!=1: raise ValueError('mixed-profile gang not yet validated')
                    per_node=Counter(gpus[g]['node'] for g in group)
                    if any(s['vram_bytes_per_gpu']>gpus[g]['memory_bytes'] for g in group): raise ValueError('GPU stage exceeds VRAM capacity')
                    if any(s['cpu_cores_per_gpu']*n+lease_hosts.get(node,{'cpu':0})['cpu']>nodes[node]['cpu_cores'] or s['ram_bytes_per_gpu']*n+lease_hosts.get(node,{'ram':0})['ram']>nodes[node]['ram_bytes'] for node,n in per_node.items()):
                        raise ValueError('GPU gang exceeds host resources')
                    if any(gpus[g]['profile'] not in traces[st['trace']]['declared_profiles'] for g in group): raise ValueError('trace profile incompatibility')
                    used_gpus.update(group)
            else:
                if ('src' in st)==('src_stage' in st): raise ValueError('network needs exactly one source form')
                if st['dst'] not in nodes: raise ValueError('unknown network destination')
                s.update(dst=st['dst'],bytes=integer(st['bytes'],'network bytes',1),cpu_cores=integer(st.get('cpu_cores',0),'network CPU'),ram_bytes=integer(st.get('ram_bytes',0),'network RAM'))
                if 'src' in st:
                    if st['src'] not in nodes: raise ValueError('unknown network source')
                    s['src']=st['src']
                else:s.update(src_stage=st['src_stage'],src_rank=integer(st.get('src_rank',0),'src_rank'))
            by_id[sid]=s;stages.append(s);count+=1
        visiting=set();visited=set()
        def visit(sid):
            if sid not in by_id: raise ValueError(f'unknown dependency {sid}')
            if sid in visiting: raise ValueError('DAG cycle detected')
            if sid in visited:return
            visiting.add(sid)
            for dep in by_id[sid]['depends_on']:visit(dep)
            visiting.remove(sid);visited.add(sid)
        for s in stages:visit(s['id'])
        for s in stages:
            if s['kind']=='gpu':
                if any(i not in s['depends_on'] or by_id[i]['kind']!='network' for i in s['input_stages']):raise ValueError('GPU input stages must be direct network dependencies')
                targets={by_id[i]['dst'] for i in s['input_stages']}
                if targets and any(not {gpus[g]['node'] for g in group}.issubset(targets) for group in s['gpu_groups']):raise ValueError('GPU placement lacks declared input delivery')
            elif s['kind']=='network':
                if 'src_stage' in s:
                    source=by_id.get(s['src_stage'])
                    if not source or source['kind']!='gpu' or s['src_stage'] not in s['depends_on']:raise ValueError('src_stage must be a direct GPU dependency')
                    if any(s['src_rank']>=len(group) for group in source['gpu_groups']):raise ValueError('source rank out of range')
                    sources={gpus[group[s['src_rank']]]['node'] for group in source['gpu_groups']}
                else:sources={s['src']}
                if any(src==s['dst'] or not reachable(src,s['dst']) for src in sources):raise ValueError('network flow requires a connected, distinct destination')
                if any(s['cpu_cores']+lease_hosts.get(src,{'cpu':0})['cpu']>nodes[src]['cpu_cores'] or s['ram_bytes']+lease_hosts.get(src,{'ram':0})['ram']>nodes[src]['ram_bytes'] for src in sources):raise ValueError('network resources exceed source capacity')
        if lease:
            # Close job admission over future host requests. Per-node max stage
            # demand permits serial progress without cross-job resource cycles.
            budget={}
            for stage in stages:
                demands={}
                if stage['kind']=='cpu':demands[stage['node']]={'cpu':stage['cpu_cores'],'ram':stage['ram_bytes']}
                elif stage['kind']=='gpu':
                    counts=Counter(gpus[g]['node'] for g in lease['gpu_group'])
                    demands={n:{'cpu':stage['cpu_cores_per_gpu']*count,'ram':stage['ram_bytes_per_gpu']*count} for n,count in counts.items()}
                else:
                    node=stage.get('src')
                    if node is None:node=gpus[lease['gpu_group'][stage['src_rank']]]['node']
                    demands[node]={'cpu':stage['cpu_cores'],'ram':stage['ram_bytes']}
                for node,demand in demands.items():
                    v=budget.setdefault(node,{'cpu':0,'ram':0});v['cpu']=max(v['cpu'],demand['cpu']);v['ram']=max(v['ram'],demand['ram'])
            for node,demand in budget.items():
                resident=lease_hosts.get(node,{'cpu':0,'ram':0})
                if resident['cpu']+demand['cpu']>nodes[node]['cpu_cores'] or resident['ram']+demand['ram']>nodes[node]['ram_bytes']:
                    raise ValueError('closed job lease exceeds host capacity')
            lease['stage_host_budget']=budget
        normalized={'id':jid,'tenant':ident(job.get('tenant','default'),'tenant'),'arrival_ps':arrival,'stages':stages}
        if lease: normalized['lease']=lease
        if 'source' in job:
            if not isinstance(job['source'],dict):raise ValueError('job source must be provenance object')
            normalized['source']=job['source']
        if 'deadline_ps' in job: normalized['deadline_ps']=integer(job['deadline_ps'],'deadline_ps',arrival)
        jobs.append(normalized)
    if count>55000: raise ValueError('too many stage listener ports')
    return cluster,{'schema_version':1,'scheduler':scheduler,'time_limit_ps':limit,'nodes':list(nodes.values()),'gpus':list(gpus.values()),'links':links,'jobs':jobs,'used_gpus':sorted(used_gpus),'trace_inputs':traces,'source_scenario':str(path),'cluster_config':str(cfg_path),'provenance':raw.get('provenance',{})}
