#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.workload import import_pai,compile_records
from ai_cluster_agent.job_workload import import_jobs,validate_template
p=argparse.ArgumentParser(description='Auditable PAI records and explicit synthetic trace templates')
s=p.add_subparsers(dest='cmd',required=True)
i=s.add_parser('import-pai');i.add_argument('--task-csv',required=True);i.add_argument('--job-csv');i.add_argument('--output',required=True);i.add_argument('--source-kind',required=True,choices=['pai_v2020_user_supplied','synthetic_fixture']);i.add_argument('--headerless',action='store_true');i.add_argument('--limit',type=int);i.add_argument('--memory-unit',choices=['GB','GiB'],default='GB')
c=s.add_parser('compile');c.add_argument('--import-dir',required=True);c.add_argument('--template',required=True);c.add_argument('--output',required=True);c.add_argument('--time-scale',default='1');c.add_argument('--limit',type=int)
j=s.add_parser('import-jobs');j.add_argument('--data',required=True);j.add_argument('--audit',required=True);j.add_argument('--output',required=True);j.add_argument('--source-kind',required=True,choices=['pai_v2020_user_supplied','synthetic_fixture']);j.add_argument('--memory-unit',required=True,choices=['GB','GiB']);j.add_argument('--workload',default='bert');j.add_argument('--single-role',default='PyTorchWorker');j.add_argument('--gpu-counts',default='2,4,8');j.add_argument('--limit',type=int);j.add_argument('--template',action='append',default=[]);j.add_argument('--require-template',action='store_true')
v=s.add_parser('validate-ai-template');v.add_argument('--template',required=True)
a=p.parse_args()
try:
 if getattr(a,'limit',None) is not None and a.limit<=0:raise ValueError('limit must be positive')
 if a.cmd=='import-pai':v=import_pai(a.task_csv,a.output,a.source_kind,a.job_csv,a.headerless,a.limit,a.memory_unit);print(json.dumps(v['counts'],indent=2))
 elif a.cmd=='import-jobs':
  v=import_jobs(a.data,a.audit,a.output,source_kind=a.source_kind,memory_unit=a.memory_unit,workload=a.workload,single_role=a.single_role,gpu_counts=tuple(int(x) for x in a.gpu_counts.split(',') if x),limit=a.limit,template_files=a.template,require_template=a.require_template);print(json.dumps(v['counts'],indent=2));sys.exit(0 if v['counts']['accepted'] else 2)
 elif a.cmd=='validate-ai-template':
  v=validate_template(a.template);print(json.dumps({'contract_valid':True,'status':v['status'],'hardware_accuracy_validated':False}))
 else:v=compile_records(a.import_dir,a.template,a.output,a.time_scale,a.limit);print(json.dumps({'compiled':True,'jobs':len(v['jobs']),'output':a.output},indent=2))
except (ValueError,OSError,KeyError,TypeError) as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
