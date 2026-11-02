#!/usr/bin/env python3
"""Recover original public tables with publisher archive/CSV checksums."""
import argparse,json,shutil,sys,tarfile,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT
from ai_cluster_agent.trace_catalog import sha256
CHECKSUMS={
 'task':('pai_task_table','cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5','6954802b457305f8a9e480ef97c40060baee59649fd3adc62c5a1e048aa058de'),
 'job':('pai_job_table','5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0','379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c'),
 'group_tag':('pai_group_tag_table','722fef30b7fb7aa50dabd79155614b5423a9d65cf45a9b26c590d57725423a14','d23fcb56d88b2976fda4a62708d77b2a8c98635c4b443f100ed5553d4cd07fbe'),
 'machine_spec':('pai_machine_spec','cc0d38a4045af1b1af8179de8b1b54b1ddd995e6160d6d061a6b1000f1276c2d','251e9e33649155a6a935fdc1dc0e90cd4698206936b60bd8fce60ff2ccd51439'),
 'instance':('pai_instance_table','1bf1e423a7ce3f8d086699801c362fd56a7182abdb234139e5ebbed97995ca06','b179f7d7e0927a6663d719b728c92640447c5a0fc3c6e4edff31e7207ab9dd17')}
p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT/'data/cluster-trace-gpu-v2020'));p.add_argument('--tables',nargs='+',choices=list(CHECKSUMS),default=['task','job']);a=p.parse_args()
dest=Path(a.output).resolve();dest.mkdir(parents=True,exist_ok=True)
manifest_path=dest/'download-manifest.json'
manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'publisher_schema':'https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2020/README.md','tables':[]}
results={entry['table']:entry for entry in manifest['tables']}
for key in a.tables:
 name,archive_sha,csv_sha=CHECKSUMS[key];archive=dest/(name+'.tar.gz');csv=dest/(name+'.csv')
 url='https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/'+archive.name
 print('Checking/downloading '+name,flush=True)
 if not archive.exists():
  partial=dest/(archive.name+'.part')
  try:
   with urllib.request.urlopen(url,timeout=60) as response,partial.open('wb') as output:shutil.copyfileobj(response,output,1024*1024)
   if sha256(partial)!=archive_sha:raise ValueError('archive checksum differs from publisher')
   partial.rename(archive)
  except Exception as e:raise SystemExit(f'Download failed for {name}: {e}')
 if sha256(archive)!=archive_sha:raise SystemExit('existing archive checksum mismatch; not overwriting')
 if not csv.exists():
  csv_partial=dest/(csv.name+'.part')
  found=False
  with tarfile.open(archive,'r|gz') as t:
   for member in t:
    if Path(member.name).name!=csv.name:continue
    if not member.isfile() or member.size>8*1024**3:raise SystemExit('unexpected table member')
    if shutil.disk_usage(dest).free < member.size+256*1024**2:raise SystemExit('insufficient space for table extraction')
    with t.extractfile(member) as source,csv_partial.open('wb') as output:shutil.copyfileobj(source,output,1024*1024)
    found=True;break
  if not found:raise SystemExit('CSV member not found')
  if sha256(csv_partial)!=csv_sha:raise SystemExit('extracted CSV checksum differs from publisher')
  csv_partial.rename(csv)
 if sha256(csv)!=csv_sha:raise SystemExit('CSV checksum differs from publisher')
 results[key]={'table':key,'url':url,'archive_sha256':archive_sha,'csv':str(csv),'csv_sha256':csv_sha,'verified':True}
 manifest['tables']=list(results.values())
 temporary_manifest=manifest_path.with_suffix('.json.part')
 temporary_manifest.write_text(json.dumps(manifest,indent=2)+'\n');temporary_manifest.replace(manifest_path)
 print(name+' verified',flush=True)
