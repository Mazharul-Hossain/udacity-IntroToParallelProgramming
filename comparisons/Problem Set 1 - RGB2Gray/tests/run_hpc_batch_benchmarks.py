#!/usr/bin/env python3
"""CPU/CUDA analogue of the Mac batch sweep; run inside a Slurm GPU allocation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess


def output(cmd):
    return subprocess.check_output(cmd, universal_newlines=True, stderr=subprocess.STDOUT).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    record = args.output
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for name, cmd in {'cpu': ['lscpu'], 'gpu': ['nvidia-smi', '-q'],
                      'compiler': ['g++', '--version'], 'cuda': ['nvcc', '--version']}.items():
        (record/(name+'-info.txt')).write_text(output(cmd)+'\n')
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), hostname=platform.node(),
        platform=platform.platform(), job_id=os.environ.get('SLURM_JOB_ID'),
        cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        batches=[1,4,16,64,256], rounds=3, warmups=10, repeats=30,
        scopes={'host': 'Preallocated pageable host RGBA to host gray; cudaMalloc, H2D, launch, D2H, cudaFree and sync timed.',
                'resident': 'Input uploaded once; timed output cudaFree/cudaMalloc, kernel submission and device sync. Readback/validation outside timer; not event-only kernel timing.'},
        layout='Same image materialized B times; CUDA images stacked vertically, original 32x32 block and kernel indexing retained.',
        limitations='Native allocation strategies differ: CUDA cudaMalloc/cudaFree versus MLX allocator. No pinned host-memory optimization. CPU single-thread original loop, default Release target ISA.',
        environment={k:env[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')})
    for label in ('cpu','cuda'):
        exe=args.build/('batch_'+label)
        metadata.setdefault('executables_sha256',{})[label]=hashlib.sha256(exe.read_bytes()).hexdigest()
        (record/(label+'-libraries.txt')).write_text(output(['ldd',str(exe)])+'\n')
        flags=args.build/'CMakeFiles'/('batch_'+label+'.dir')/'flags.make'
        (record/(label+'-flags.make')).write_bytes(flags.read_bytes())
    (record/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    rows=[]
    cells=[('cpu','host'),('cuda','host'),('cuda','resident')]
    batches=metadata['batches']
    for r in range(3):
        for b in batches if r%2==0 else list(reversed(batches)):
            start=(r+batches.index(b))%len(cells)
            for label,scope in cells[start:]+cells[:start]:
                cmd=[str(args.build/('batch_'+label)),str(args.input),str(b),scope,'10','30','same']
                result=subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      universal_newlines=True)
                logfile=f'{label}-{scope}-b{b}-r{r+1}.log'
                (record/logfile).write_text(result.stdout+result.stderr)
                if result.returncode: raise RuntimeError('Failed: '+str(record/logfile))
                data=json.loads(next(l[len('BATCH_JSON '):] for l in result.stdout.splitlines() if l.startswith('BATCH_JSON ')))
                assert data['correctness']=='exact' and len(data['samples_ms'])==30
                assert data['backend']==label and data['scope']==scope and data['batch']==b and data['pattern']=='same'
                assert all(math.isfinite(v) and v>0 for v in data['samples_ms'])
                assert abs(data['median_ms']-statistics.median(data['samples_ms']))<1e-8
                rows.append(dict(backend=label,scope=scope,batch=b,round=r+1,command=cmd,result=data))
                (record/'rounds.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(f'round {r+1}, batch {b}: all three comparisons exact',flush=True)
    summary=[]
    for b in batches:
        for label,scope in cells:
            chosen=[x for x in rows if x['batch']==b and x['backend']==label and x['scope']==scope]
            samples=[v for row in chosen for v in row['result']['samples_ms']]
            median=statistics.median(samples)
            pixels=chosen[0]['result']['width']*chosen[0]['result']['height']*b
            summary.append(dict(backend=label,scope=scope,batch=b,samples=len(samples),median_ms=median,
                images_per_second=b*1000/median,megapixels_per_second=pixels/median/1000,
                per_round_medians_ms=[x['result']['median_ms'] for x in chosen]))
    (record/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
