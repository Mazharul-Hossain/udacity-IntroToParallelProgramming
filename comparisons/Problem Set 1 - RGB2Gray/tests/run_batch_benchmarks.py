#!/usr/bin/env python3
"""Sweep same-image batches with synchronized host and GPU-resident timing scopes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_build import framework_build_metadata


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def main():
    root = Path(__file__).resolve().parents[1]
    local_results = root.parents[1] / '.local-reports' / 'comparisons' / root.name / 'results'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=root / 'build/mlx')
    parser.add_argument('--input', type=Path, default=root / 'data/cinque_terre_small.jpg')
    parser.add_argument('--batches', nargs='+', type=int, default=[1, 4, 16, 64, 256])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output', type=Path, default=local_results /
                        ('mac-batch-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    args = parser.parse_args()
    if not 1 <= args.rounds <= 20 or not 1 <= args.warmups <= 1000000 or not 1 <= args.repeats <= 1000000:
        parser.error('Invalid rounds/warmups/repeats')
    if not args.batches or any(b < 1 or b > 1000000 for b in args.batches) or len(set(args.batches)) != len(args.batches):
        parser.error('Batch sizes must be distinct positive counts <=1000000')
    build, image, record = args.build.resolve(), args.input.resolve(), args.output.resolve()
    cells = [('cpu', 'host'), ('mlx_ops', 'host'), ('mlx_metal', 'host'),
             ('mlx_ops', 'resident'), ('mlx_metal', 'resident')]
    binaries = {name: build / ('batch_' + name) for name, _ in cells}
    for path in list(binaries.values()) + [image]:
        if not path.is_file():
            parser.error('Missing file: ' + str(path))
    record.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MLX_ENABLE_TF32='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    profile = json.loads(output(['system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType', '-json']))
    hw, gpu = profile['SPHardwareDataType'][0], profile['SPDisplaysDataType'][0]
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(),
        machine={k: hw.get(k) for k in ('machine_name', 'machine_model', 'chip_type', 'physical_memory')},
        gpu={k: gpu.get(k) for k in ('_name', 'sppci_model', 'sppci_cores', 'spdisplays_metal')},
        macos=platform.mac_ver()[0], logical_cpus=output(['sysctl', '-n', 'hw.ncpu']),
        clang=output(['/usr/bin/c++', '--version']).splitlines()[0],
        gfortran=output(['gfortran', '--version']).splitlines()[0],
        packages=output(['brew', 'list', '--versions', 'mlx', 'mlx-c', 'opencv']),
        input=str(image), input_sha256=sha(image), batches=args.batches, rounds=args.rounds,
        warmups=args.warmups, repeats=args.repeats,
        environment={k: env[k] for k in ('MLX_ENABLE_TF32', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        scope_host='Preallocated host RGBA batch to completed host gray; GPU input creation/copy, graph, output copy, resource cleanup and sync included. CPU is original single-thread vectorized loop.',
        scope_resident='Input materialized once before warmup; each timed call creates fresh output graph and evaluates uint8 result, then synchronizes. Includes host dispatch/graph/output allocation, excludes input upload and output readback. Not GPU-event kernel-only time.',
        validation='Every warmup and timed batch checked byte-exact outside interval; resident readback outside interval; checks affect cache state.',
        batch_layout='Contiguous RGBA bytes, same image physically copied B times; flattened pixel dimension for both backends.',
        limitations='Interactive Mac; no exclusive load, clock or thermal control. Repeated image and warm buffers. Single-thread CPU baseline; no multithreaded CPU or Apple image-library comparison.',
        executables_sha256={k: sha(v) for k, v in binaries.items()})
    metadata.update(framework_build_metadata(build))
    (record / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    sources = [root/'CMakeLists.txt']
    for folder in ('common','cpu','mlx_ops','mlx_metal','tests'):
        sources += [p for p in (root/folder).iterdir() if p.is_file() and p.suffix in ('.f90','.cpp','.h','.hpp','.metal','.py')]
    (record/'source.sha256').write_text(''.join(sha(p)+'  '+str(p.relative_to(root))+'\n' for p in sorted(sources)))
    for name, exe in binaries.items():
        (record/(name+'-libraries.txt')).write_text(output(['otool','-L',str(exe)])+'\n')
        flags=build/'CMakeFiles'/('batch_'+name+'.dir')/'flags.make'
        (record/(name+'-flags.make')).write_bytes(flags.read_bytes())
    (record/'CMakeCache.txt').write_bytes((build/'CMakeCache.txt').read_bytes())
    rows=[]
    for r in range(args.rounds):
        # Reverse sweep direction and rotate backend/scope order between rounds.
        sizes=args.batches if r%2 == 0 else list(reversed(args.batches))
        for b in sizes:
            start=(r+args.batches.index(b))%len(cells)
            for name, scope in cells[start:]+cells[:start]:
                cmd=[str(binaries[name]),str(image),str(b),scope,str(args.warmups),str(args.repeats),'same']
                before=os.getloadavg()
                result=subprocess.run(cmd,env=env,capture_output=True,text=True)
                filename=f'{name}-{scope}-b{b}-r{r+1}.log'
                (record/filename).write_text(result.stdout+result.stderr)
                if result.returncode:
                    raise RuntimeError('Batch failed: '+str(record/filename))
                data=json.loads(next(l[len('BATCH_JSON '):] for l in result.stdout.splitlines() if l.startswith('BATCH_JSON ')))
                assert data['correctness']=='exact' and len(data['samples_ms'])==args.repeats
                assert data['batch']==b and data['scope']==scope and data['backend']==name
                assert data['pattern']=='same'
                rows.append(dict(backend=name,scope=scope,batch=b,round=r+1,load_before=before,
                                 load_after=os.getloadavg(),command=cmd,result=data))
                (record/'rounds.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(f'round {r+1}, batch {b}: all five comparisons exact',flush=True)
    summary=[]
    for b in args.batches:
        for name, scope in cells:
            selected=[x for x in rows if x['backend']==name and x['scope']==scope and x['batch']==b]
            samples=sorted(v for row in selected for v in row['result']['samples_ms'])
            median=statistics.median(samples)
            pixels=selected[0]['result']['width']*selected[0]['result']['height']*b
            summary.append(dict(backend=name,scope=scope,batch=b,samples=len(samples),median_ms=median,
                images_per_second=b*1000/median,megapixels_per_second=pixels/median/1000,
                per_round_medians_ms=[x['result']['median_ms'] for x in selected]))
    (record/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(record,flush=True)
    for x in summary:
        print('{batch:3} {backend:10} {scope:8} {median_ms:.4f} ms {images_per_second:.0f} images/s'.format(**x))


if __name__=='__main__':
    main()
