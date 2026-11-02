"""Sourced GPU fragments with explicitly constructed ranks/communication, never verified training."""
import csv
import gzip
import lzma
from pathlib import Path
import re
from .job_workload import dump, validate_template
from .trace_catalog import inspect_commandlist, sha256


def instruction_count(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else lzma.open if path.suffix == '.xz' else open
    with opener(path, 'rt') as f:
        count = sum(bool(re.match(r'^\s*[0-9a-fA-F]+\s+[0-9a-fA-F]{8}\s+\d+\s+', line)) for line in f)
    if not count:
        raise ValueError('header-only or unsupported instruction trace; actual instruction records required')
    return count


def build_synthetic_template(commandlist, source_file, output, message_bytes=1024):
    if type(message_bytes) is not int or message_bytes <= 0:
        raise ValueError('positive explicit synthetic message bytes required')
    commandlist = Path(commandlist).resolve(); source_file = Path(source_file).resolve(); output = Path(output).resolve()
    if output.exists():
        raise ValueError('template output exists')
    inspected = inspect_commandlist(commandlist)
    # Prevent labeling an unrelated microbenchmark as a backprop fragment.
    for kernel in inspected['kernels']:
        kernel_path=Path(kernel['path'])
        opener=gzip.open if kernel_path.suffix=='.gz' else lzma.open if kernel_path.suffix=='.xz' else open
        with opener(kernel_path,'rt') as f:
            header=''.join(next(f, '') for _ in range(100))
        if not re.search(r'-kernel name\s*=.*bpnn_',header):
            raise ValueError('backprop kernel name evidence required; unrelated traces cannot be relabeled')
    if 'bpnn_' not in source_file.read_text():
        raise ValueError('backprop source context required')
    counts = [instruction_count(k['path']) for k in inspected['kernels']]
    source_digest = sha256(source_file)
    output.mkdir(parents=True)
    evidence = {'schema_version':1, 'status':'explicit_synthetic',
        'original_commandlist': str(commandlist), 'commandlist_sha256': sha256(commandlist),
        'local_source_context': {'path':str(source_file),'sha256':source_digest,
                                 'capture_to_source_correspondence_verified':False},
        'kernels': [{'path':k['path'],'sha256':k['sha256'],'binary_version':k['binary_version'],
                     'instruction_records':n} for k,n in zip(inspected['kernels'],counts)],
        'constructed': {'rank_count':2,'rank_semantics':'duplicate single-device GPU fragment for each rank; not observed multi-rank execution',
                        'communication':'one artificial AllReduce dependency after both fragments',
                        'message_bytes':message_bytes,'byte_semantics':'input_bytes_per_rank',
                        'resources':'explicit fixture budget, not recovered production or measured memory/CPU'},
        'omitted':'CPU portions, real distributed gradients, training iteration boundaries and captured collective traffic',
        'boundary':'GPU fragment instructions exist; distributed training and communication are synthetic; not BERT'}
    dump(output/'source.json', evidence)
    trace = {'path':str(commandlist),'sha256':sha256(commandlist),
             'kernels':[{'sha256':k['sha256'],'binary_version':k['binary_version']} for k in inspected['kernels']],
             'hardware':{'binary_versions':inspected['binary_versions'],
                         'capture_gpu':'board unknown; architecture headers only',
                         'model_profile':'unselected; synthetic asset not hardware calibrated'}}
    req = {'instances':2,'gpu_per_instance':'1','cpu_cores_per_instance':'1',
           'host_memory_per_instance':{'value':'1','unit':'GB'}}
    template = {'schema_version':1,'kind':'ai_job_template','status':'synthetic',
        'workload':'rodinia_backprop_fragment_synthetic',
        'description':'Explicit two-rank replay of local backprop GPU fragments with artificial communication; not full training or BERT',
        'rank_count':2,'required_gpu_type':None,'resources_by_role':{'SyntheticWorker':req},
        'rank_mapping':[{'rank':i,'role':'SyntheticWorker','instance':i,'gpu_slot':0} for i in range(2)],
        'source':{'kind':'explicit_synthetic','description':evidence['boundary'],
                  'artifacts':[{'path':'source.json','sha256':sha256(output/'source.json')},
                               {'path':str(source_file),'sha256':source_digest}]},
        'stages':[{'id':f'fragment-{i}','kind':'compute','ranks':[i],'depends_on':[], 'trace':trace} for i in range(2)] +
                 [{'id':'synthetic-allreduce','kind':'communication','ranks':[0,1],
                   'depends_on':['fragment-0','fragment-1'],'operation':'allreduce','bytes':message_bytes,
                   'byte_semantics':'input_bytes_per_rank'}]}
    dump(output/'template.json',template)
    validate_template(output/'template.json')
    # A declared synthetic job used only to exercise exact importer binding.
    data=output/'fixture-data'; audit=output/'fixture-audit';data.mkdir();audit.mkdir()
    rows={'pai_job_table':[['synthetic-fragment-job','synthetic-id','fixture-user','Terminated',1,2]],
          'pai_task_table':[['synthetic-fragment-job','SyntheticWorker',2,'Terminated',1,2,100,1,100,'unknown']],
          'pai_group_tag_table':[['synthetic-id','fixture-user','','','rodinia_backprop_fragment_synthetic']],
          'pai_instance_table':[['synthetic-fragment-job','SyntheticWorker',f'i{i}',f'w{i}','synthetic-id','Terminated',1,2,f'synthetic-host-{i}'] for i in range(2)]}
    for name, values in rows.items():
        with (data/(name+'.csv')).open('w',newline='') as f:csv.writer(f).writerows(values)
    dump(audit/'summary.json',{'schema_version':1,'scope':'explicit synthetic fixture, not empirical audit',
         'sources':{name:{'sha256':sha256(data/(name+'.csv'))} for name in rows},
         'instance_audit':{'structurally_verified_jobs':1},'authenticity_verified':False})
    with (audit/'structural_candidates.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['job_name','job_id','arrival','total_gpu','gpu_instances','roles','required_type','workload','group_id'],
          ['synthetic-fragment-job','synthetic-id',1,2,2,'SyntheticWorker','','rodinia_backprop_fragment_synthetic','']])
    return {'template':str(output/'template.json'),'status':'synthetic','instruction_records':counts,
            'gpu_training_verified':False,'allreduce_runtime_implemented':False}
