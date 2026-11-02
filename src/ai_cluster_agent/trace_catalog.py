"""Inspect immutable trace inputs; architecture alignment is not hardware calibration."""
import gzip
import hashlib
import lzma
from pathlib import Path
import re


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def binary_version(path):
    path=Path(path)
    opener=lzma.open if path.suffix=='.xz' else gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:
        for index,line in enumerate(f):
            match=re.match(r'\s*-binary version\s*=\s*(\d+)',line)
            if match:return int(match.group(1))
            if index>=100:break
    raise ValueError(f'kernel trace has no binary architecture tag: {path}')


def model_binary_version(path):
    text=Path(path).read_text()
    values={}
    for line in text.splitlines():
        m=re.match(r'\s*-gpgpu_compute_capability_(major|minor)\s+(\d+)',line)
        if m:values[m.group(1)]=int(m.group(2))
    if set(values)!={'major','minor'}:raise ValueError(f'model architecture missing: {path}')
    return 10*values['major']+values['minor']


def inspect_commandlist(path):
    path=Path(path).resolve()
    if not path.is_file():raise ValueError(f'trace commandlist missing: {path}')
    kernels=[]
    for line in path.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('MemcpyHtoD,'):continue
        kernel=(path.parent/line).resolve()
        if not kernel.is_file():raise ValueError(f'kernel trace missing: {kernel}')
        version=binary_version(kernel)
        if version not in {35,60,61,70,75,80,86}:raise ValueError(f'unsupported trace binary version {version}')
        kernels.append({'path':str(kernel),'binary_version':version,'sha256':sha256(kernel)})
    if not kernels:raise ValueError('trace has no kernel')
    return {'commandlist':str(path),'commandlist_sha256':sha256(path),'kernels':kernels,'binary_versions':sorted({k['binary_version'] for k in kernels})}
