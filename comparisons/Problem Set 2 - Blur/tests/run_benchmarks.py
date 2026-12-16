#!/usr/bin/env python3
"""Blur consumer benchmark; same protocol on Mac and allocated HPC NVIDIA nodes."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_build import framework_build_metadata


def output(cmd):
    return subprocess.check_output(cmd,universal_newlines=True,stderr=subprocess.STDOUT).strip()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[1]
    local_results=root.parents[1]/'.local-reports'/'comparisons'/root.name/'results'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform',choices=['mac','hpc'],required=True)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--include-mlx',action='store_true',help='Include mlx_ops on HPC')
    parser.add_argument('--profile-stages',action='store_true',help='Add synchronized mlx_ops stage diagnostics')
    args=parser.parse_args()
    if args.profile_stages and args.platform=='hpc' and not args.include_mlx:
        parser.error('--profile-stages on HPC requires --include-mlx')
    build=args.build.resolve()
    image=root/'data/cinque_terre_small.jpg'
    record=args.output or local_results/(args.platform+'-batch-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    record.mkdir(parents=True,exist_ok=False)
    cells=[('cpu','host')]
    for backend in (['mlx_ops','mlx_metal'] if args.platform=='mac' else
                    ['cuda']+(['mlx_ops'] if args.include_mlx else [])):
        cells.extend([(backend,'host'),(backend,'resident')])
    if args.profile_stages:cells.append(('mlx_ops','stages'))
    executables={name:build/('blur_'+name) for name,_ in cells}
    for path in executables.values():
        if not path.is_file():raise RuntimeError('Missing executable '+str(path))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MLX_ENABLE_TF32='0')
    commands={'compiler':['c++','--version']}
    if args.platform=='mac':
        commands.update(machine=['system_profiler','SPHardwareDataType','SPDisplaysDataType','-json'],
                        fortran=['gfortran','--version'],packages=['brew','list','--versions','mlx','mlx-c','opencv'])
    else:commands.update(cpu=['lscpu'],gpu=['nvidia-smi','-q'],cuda=['nvcc','--version'])
    for name,cmd in commands.items():(record/(name+'-info.txt')).write_text(output(cmd)+'\n')
    metadata=dict(started_utc=datetime.now(timezone.utc).isoformat(),hostname=platform.node(),os=platform.platform(),
        input_sha256=digest(image),width=557,height=313,filter_width=9,sigma=2,batches=[1,4,16],rounds=3,
        warmups=3,repeats=10,job_id=os.environ.get('SLURM_JOB_ID'),cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
        environment={k:env[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MLX_ENABLE_TF32')},
        scope_host='Host RGBA batch and host filter to completed host RGBA output; setup, allocation, copies, fresh graph/kernel work, cleanup and sync included.',
        scope_resident='Input/filter uploaded once, temporary CUDA channels retained, output replacement and fresh graph/kernel work plus sync timed. Readback and validation excluded. Host wall clock, not GPU-event kernel time.',
        cpu='Original serial reference including its six temporary channel allocations per image.',
        limitations='Native allocators and kernel layouts differ. CUDA submits original kernels per image; MLX processes a tensor batch. No pinned host memory, controlled clocks, thermals or exclusive host load.',
        executable_sha256={k:digest(v) for k,v in executables.items()})
    if args.profile_stages:
        metadata['scope_stages']='MLX-only diagnostic: fresh input/filter, graph/evaluation, readback and cleanup; synchronize after every stage. Extra barriers alter scheduling versus host scope.'
    metadata.update(framework_build_metadata(build))
    (record/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    sources=[root/'CMakeLists.txt']
    for folder in ('common','cpu','cuda','mlx_ops','mlx_metal','tests'):
        sources.extend(p for p in (root/folder).iterdir() if p.is_file())
    sources.append(root.parent/'Problem Set 1 - RGB2Gray/common/utils.h')
    sources.append(root.parent/'Problem Set 1 - RGB2Gray/common/mlx_stage_timing.hpp')
    (record/'source.sha256').write_text(''.join(digest(p)+'  '+os.path.relpath(str(p),str(root))+'\n' for p in sorted(sources)))
    for backend,exe in executables.items():
        (record/(backend+'-libraries.txt')).write_text(output(['otool','-L',str(exe)] if args.platform=='mac' else ['ldd',str(exe)])+'\n')
        (record/(backend+'-flags.make')).write_bytes((build/'CMakeFiles'/('blur_'+backend+'.dir')/'flags.make').read_bytes())
    rows=[]
    for r in range(3):
        batches=metadata['batches'] if r%2==0 else list(reversed(metadata['batches']))
        for b in batches:
            first=(r+metadata['batches'].index(b))%len(cells)
            for backend,scope in cells[first:]+cells[:first]:
                cmd=[str(executables[backend]),'--benchmark',str(image),str(b),scope,'3','10','9']
                run=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                   universal_newlines=True,timeout=600)
                name='{}-{}-b{}-r{}.log'.format(backend,scope,b,r+1)
                (record/name).write_text(run.stdout+run.stderr)
                if run.returncode:raise RuntimeError('Failed '+str(record/name))
                data=json.loads(next(l[len('BLUR_JSON '):] for l in run.stdout.splitlines() if l.startswith('BLUR_JSON ')))
                assert data['backend']==backend and data['scope']==scope and data['batch']==b and data['correctness']=='exact'
                assert data['filter_width']==9 and data['repeats']==10 and data['warmups']==3
                assert len(data['samples_ms'])==10 and all(math.isfinite(v) and v>0 for v in data['samples_ms'])
                assert abs(statistics.median(data['samples_ms'])-data['median_ms'])<1e-8
                if scope=='stages':
                    stages=data['stage_samples_ms']
                    assert data['timing_kind']=='synchronized_stage_diagnostic'
                    assert set(stages)=={'input_prepare','compute','readback','cleanup'}
                    for name,values in stages.items():
                        assert len(values)==10 and all(math.isfinite(v) and v>=0 for v in values)
                        assert abs(statistics.median(values)-data['stage_median_ms'][name])<1e-8
                    assert all(abs(sum(stages[name][i] for name in stages)-total)<1e-7
                               for i,total in enumerate(data['samples_ms']))
                rows.append(dict(backend=backend,scope=scope,batch=b,round=r+1,result=data,command=cmd))
                (record/'rounds.json').write_text(json.dumps(rows,indent=2)+'\n')
            print('round {}, batch {}: all outputs exact'.format(r+1,b),flush=True)
    summary=[]
    for b in metadata['batches']:
        for backend,scope in cells:
            chosen=[x for x in rows if x['backend']==backend and x['scope']==scope and x['batch']==b]
            samples=[v for row in chosen for v in row['result']['samples_ms']]
            median=statistics.median(samples)
            summary.append(dict(backend=backend,scope=scope,batch=b,samples=len(samples),median_ms=median,
                images_per_second=b*1000/median,per_round_medians_ms=[x['result']['median_ms'] for x in chosen]))
            if scope=='stages':
                summary[-1]['timing_kind']='synchronized_stage_diagnostic'
                summary[-1]['stage_median_ms']={name:statistics.median(
                    [v for row in chosen for v in row['result']['stage_samples_ms'][name]])
                    for name in ('input_prepare','compute','readback','cleanup')}
    (record/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(record)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
