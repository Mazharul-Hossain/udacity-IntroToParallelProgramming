#!/usr/bin/env python3
"""Same synchronized, exact-output batch protocol as RGB2Gray and Blur."""
import argparse
from datetime import datetime,timezone
import hashlib,json,math,os,platform,statistics,subprocess
from pathlib import Path


def capture(cmd):
    return subprocess.check_output(cmd,universal_newlines=True,stderr=subprocess.STDOUT).strip()


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[1]
    local_results=root.parents[1]/'.local-reports'/'comparisons'/root.name/'results'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform',choices=['mac','hpc'],required=True)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--include-mlx',action='store_true')
    args=parser.parse_args();build=args.build.resolve();image=root/'data/memorial.exr'
    record=args.output or local_results/(args.platform+'-batch-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    record.mkdir(parents=True,exist_ok=False)
    cells=[('cpu','host')]
    for backend in (['mlx_ops','mlx_metal'] if args.platform=='mac' else ['cuda']+(['mlx_ops'] if args.include_mlx else [])):
        cells.extend([(backend,'host'),(backend,'resident')])
    exes={name:build/('tone_'+name) for name,_ in cells}
    for exe in exes.values():
        if not exe.is_file():raise RuntimeError('Missing '+str(exe))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MLX_ENABLE_TF32='0',OPENCV_IO_ENABLE_OPENEXR='1')
    commands={'compiler':['c++','--version']}
    if args.platform=='mac':commands.update(packages=['brew','list','--versions','mlx','mlx-c','opencv'],fortran=['gfortran','--version'])
    else:commands.update(cpu=['lscpu'],gpu=['nvidia-smi','-q'],cuda=['nvcc','--version'],fortran=['gfortran','--version'])
    for name,cmd in commands.items():(record/(name+'-info.txt')).write_text(capture(cmd)+'\n')
    metadata=dict(started_utc=datetime.now(timezone.utc).isoformat(),hostname=platform.node(),platform=platform.platform(),input_sha256=digest(image),
        image='memorial.exr',width=256,height=384,bins=1024,batches=[1,4,16],rounds=3,warmups=3,repeats=10,
        job_id=os.environ.get('SLURM_JOB_ID'),environment={k:env[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MLX_ENABLE_TF32','OPENCV_IO_ENABLE_OPENEXR')},
        scope_host='Host log-luminance batch to completed host min/max and uint32 exclusive CDF; setup/copies/allocation/release/sync included.',
        scope_resident='Input retained; recomputed output and completion timed. Batched CUDA reuses output/workspace buffers and retains extrema on device; MLX builds fresh output graphs. Final output readback/check outside timer; not kernel-only timing.',
        excludes=['HDR decoding','RGB/xyY/log preprocessing','tone-map rendering','batch packing','validation'],
        limitations='Original serial CPU reference; differing algorithms and allocators. Interactive Mac and uncontrolled host load/clocks/thermals. No cross-host transcendental bit-identity claim.',
        executable_sha256={k:digest(p) for k,p in exes.items()})
    if args.platform=='mac':
        hw=json.loads(capture(['system_profiler','SPHardwareDataType','SPDisplaysDataType','-json']))
        metadata['machine']=[{k:d.get(k) for k in ('machine_name','machine_model','chip_type','physical_memory','number_processors')} for d in hw['SPHardwareDataType']]
        metadata['gpu']=[{k:d.get(k) for k in ('_name','sppci_model','sppci_cores')} for d in hw['SPDisplaysDataType']]
        # Identify the actual installed consumer library, not the unrelated dirty framework worktree.
        prefix=Path('/Users/hossainm7/Documents/GitHub/mlx-fortran/install_grayscale')
        metadata['framework_artifacts']={str(p):digest(p) for p in [prefix/'lib/libmlxf.a']+list(prefix.rglob('mlxf.mod')) if p.is_file()}
    (record/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    sources=[root/'CMakeLists.txt',root.parent/'Problem Set 1 - RGB2Gray/common/utils.h']
    for folder in ('common','cpu','cuda','mlx_ops','mlx_metal','tests'):sources.extend(p for p in (root/folder).iterdir() if p.is_file())
    (record/'source.sha256').write_text(''.join(digest(p)+'  '+os.path.relpath(str(p),str(root))+'\n' for p in sorted(sources)))
    for name,exe in exes.items():
        (record/(name+'-libraries.txt')).write_text(capture(['otool','-L',str(exe)] if args.platform=='mac' else ['ldd',str(exe)])+'\n')
        (record/(name+'-flags.make')).write_bytes((build/'CMakeFiles'/('tone_'+name+'.dir')/'flags.make').read_bytes())
    rows=[]
    for r in range(3):
        for b in metadata['batches'] if r%2==0 else list(reversed(metadata['batches'])):
            first=(r+metadata['batches'].index(b))%len(cells)
            for name,scope in cells[first:]+cells[:first]:
                cmd=[str(exes[name]),'--benchmark',str(image),str(b),scope,'3','10','1024']
                run=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
                logfile='{}-{}-b{}-r{}.log'.format(name,scope,b,r+1);(record/logfile).write_text(run.stdout+run.stderr)
                if run.returncode:raise RuntimeError('Failed '+str(record/logfile))
                d=json.loads(next(x[len('TONE_JSON '):] for x in run.stdout.splitlines() if x.startswith('TONE_JSON ')))
                assert d['backend']==name and d['scope']==scope and d['batch']==b and d['bins']==1024 and d['correctness']=='exact'
                assert len(d['samples_ms'])==10 and all(math.isfinite(v) and v>0 for v in d['samples_ms'])
                assert abs(statistics.median(d['samples_ms'])-d['median_ms'])<1e-8
                rows.append(dict(backend=name,scope=scope,batch=b,round=r+1,result=d,command=cmd))
                (record/'rounds.json').write_text(json.dumps(rows,indent=2)+'\n')
            print('round {}, batch {}: all outputs exact'.format(r+1,b),flush=True)
    summary=[]
    for b in metadata['batches']:
        for name,scope in cells:
            chosen=[x for x in rows if (x['backend'],x['scope'],x['batch'])==(name,scope,b)]
            samples=[v for row in chosen for v in row['result']['samples_ms']];median=statistics.median(samples)
            summary.append(dict(backend=name,scope=scope,batch=b,samples=len(samples),median_ms=median,images_per_second=b*1000/median,per_round_medians_ms=[x['result']['median_ms'] for x in chosen]))
    (record/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(record);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
