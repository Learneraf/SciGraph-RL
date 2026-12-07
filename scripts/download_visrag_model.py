"""Host-side pinned HF download for a network-isolated encoding container."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REVISION='95ef596df871b606167cb7e4b7215caf1bfdf761'
BASE=f'https://huggingface.co/openbmb/VisRAG-Ret/resolve/{REVISION}/'
meta=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/openbmb/VisRAG-Ret/revision/{REVISION}?blobs=true'))
assert meta['sha']==REVISION
(ROOT/'results/v2/visrag_hf_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
folder=ROOT/'.cache/huggingface/hub/models--openbmb--VisRAG-Ret/snapshots'/REVISION
folder.mkdir(parents=True,exist_ok=True)
parts=ROOT/'.cache/visrag_download_parts';parts.mkdir(exist_ok=True)

def chunk(job):
    name,start,end=job; dest=parts/f'{name}.{start}'
    if not dest.exists() or dest.stat().st_size!=end-start+1:
        subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--max-time','600','-r',f'{start}-{end}',
                        '-o',str(dest),BASE+name+f'?part={start}'],check=True)
    assert dest.stat().st_size==end-start+1,(name,start,dest.stat().st_size)
    return dest

parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=[1,2]);parser.add_argument('--keep-parts',action='store_true');args=parser.parse_args()
for f in meta['siblings']:
    name=f['rfilename'];dest=folder/name
    if args.shard and name!=f'model-{args.shard:05d}-of-00002.safetensors': continue
    if 'lfs' not in f:
        subprocess.run(['curl','-fsSL','--retry','3','-o',str(dest),BASE+name],check=True)
        continue
    size=f['size'];step=64*1024*1024
    if dest.exists() and dest.stat().st_size==size:
        check=hashlib.sha256()
        with dest.open('rb') as source:
            while block:=source.read(8*1024*1024): check.update(block)
        if check.hexdigest()==f['lfs']['sha256']:
            print('Reusing verified',name,flush=True)
            continue
    jobs=[(name,start,min(start+step,size)-1) for start in range(0,size,step)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        paths=list(pool.map(chunk,jobs))
    h=hashlib.sha256()
    with dest.open('wb') as out:
        for path in paths:
            with path.open('rb') as part:
                while block:=part.read(8*1024*1024):out.write(block);h.update(block)
    assert h.hexdigest()==f['lfs']['sha256'],name
    print(name,size,h.hexdigest(),flush=True)
    if not args.keep_parts:
        for path in paths:path.unlink()
print('Verified requested official checkpoint files',REVISION,flush=True)
