#!/usr/bin/env python3
"""Run local backends serially, retaining raw samples, cache counters and build identities."""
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


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_build import framework_build_metadata


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(command):
    return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()


def percentile(values, fraction):
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


def main():
    source = Path(__file__).resolve().parents[1]
    local_results = source.parents[1] / '.local-reports' / 'comparisons' / source.name / 'results'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=source / 'build/mlx')
    parser.add_argument('--input', type=Path, default=source / 'data/cinque_terre_small.jpg')
    parser.add_argument('--output', type=Path,
                        default=local_results / ('mac-timing-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    parser.add_argument('--warmups', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--include-compiled', action='store_true')
    parser.add_argument('--include-uncached-metal', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 20:
        parser.error('rounds must be between 1 and 20')
    if not (1 <= args.warmups <= 1000000 and 1 <= args.repeats <= 1000000):
        parser.error('warmups and repeats must be between 1 and 1000000')
    build, image, record = args.build.resolve(), args.input.resolve(), args.output.resolve()
    names = {'cpu': 'HW1_cpu', 'mlx_ops': 'grayscale_mlx_ops', 'mlx_metal': 'grayscale_mlx_metal'}
    if args.include_compiled:
        names['mlx_compiled'] = 'grayscale_mlx_compiled'
    if args.include_uncached_metal:
        names['mlx_metal_uncached'] = 'grayscale_mlx_metal_uncached'
    for name in names.values():
        if not (build / name).is_file():
            parser.error('missing executable: ' + str(build / name))
    if not image.is_file():
        parser.error('missing input: ' + str(image))
    record.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MLX_ENABLE_TF32='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    profile = json.loads(output(['system_profiler', 'SPHardwareDataType', 'SPDisplaysDataType', '-json']))
    hw = profile['SPHardwareDataType'][0]
    gpu = profile['SPDisplaysDataType'][0]
    metadata = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'machine': {key: hw.get(key) for key in ('machine_name', 'machine_model', 'chip_type', 'physical_memory')},
        'gpu': {key: gpu.get(key) for key in ('_name', 'sppci_model', 'sppci_cores', 'spdisplays_metal')},
        'logical_cpus': int(output(['sysctl', '-n', 'hw.ncpu'])),
        'os': platform.platform(), 'macos': platform.mac_ver()[0],
        'apple_clang': output(['/usr/bin/c++', '--version']).splitlines()[0],
        'gfortran': output(['gfortran', '--version']).splitlines()[0],
        'packages': output(['brew', 'list', '--versions', 'mlx', 'mlx-c', 'opencv']),
        'cmake': output(['cmake', '--version']).splitlines()[0],
        'input': str(image), 'input_sha256': digest(image),
        'warmups_per_process': args.warmups, 'repetitions_per_process': args.repeats,
        'process_rounds': args.rounds,
        'environment': {key: env[key] for key in ('MLX_ENABLE_TF32', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        'scope': 'warm host RGBA buffer to completed host grayscale buffer; reused host buffers',
        'includes': ['MLX input copy', 'fresh graph setup (kernel/function configuration cached where indicated)', 'evaluation', 'output copy', 'final synchronization', 'adapter checks and resource release'],
        'excludes': ['JPEG decoding', 'PNG encoding', 'file I/O', 'warm-ups', 'first shader compilation', 'per-iteration correctness check'],
        'metal_source_cache': 'source loaded once per process; mlx_metal caches kernel/count by image dimensions; mlx_metal_uncached rebuilds each call',
        'compiled_cache': 'one persistent mlx_compile function; fixed input shapes reuse tracing; new graphs execute on every apply',
        'counter_meaning': 'setup_count is kernel construction/function creation; trace_count is callback invocations, NOT GPU dispatch count',
        'clock': 'std::chrono::steady_clock; each MLX sample ends after mlx_synchronize',
        'limitations': 'Interactive Mac; no exclusive-machine, clock-frequency, or thermal control. Single image size.',
        'executables_sha256': {name: digest(build / executable) for name, executable in names.items()},
    }
    tracked = [source / 'CMakeLists.txt']
    for folder in ('common', 'cpu', 'mlx_ops', 'mlx_metal', 'tests'):
        tracked += [p for p in (source / folder).iterdir()
                    if p.is_file() and p.suffix in ('.cpp', '.f90', '.h', '.hpp', '.metal', '.py')]
    (record / 'source.sha256').write_text(''.join(digest(p) + '  ' + str(p.relative_to(source)) + '\n' for p in sorted(tracked)))
    for name, executable in names.items():
        (record / (name + '-libraries.txt')).write_text(output(['otool', '-L', str(build / executable)]) + '\n')
        flags = build / 'CMakeFiles' / (executable + '.dir') / 'flags.make'
        if flags.exists():
            (record / (name + '-flags.make')).write_bytes(flags.read_bytes())
    metadata.update(framework_build_metadata(build))
    (record / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    rounds = []
    labels = list(names)
    for round_index in range(args.rounds):
        first = round_index % len(labels)
        for label in labels[first:] + labels[:first]:
            command = [str(build / names[label]), '--benchmark', str(image), str(args.warmups), str(args.repeats)]
            load_before = os.getloadavg()
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            logfile = '{}-round-{}.log'.format(label, round_index + 1)
            (record / logfile).write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError('{} failed with exit {}; see {}'.format(label, result.returncode, record / logfile))
            rows = [line[len('BENCHMARK_JSON '):] for line in result.stdout.splitlines() if line.startswith('BENCHMARK_JSON ')]
            if len(rows) != 1:
                raise RuntimeError('missing or ambiguous timing data: ' + logfile)
            data = json.loads(rows[0])
            assert data['backend'] == label and data['correctness'] == 'exact'
            assert data['warmups'] == args.warmups and data['repeats'] == args.repeats
            assert len(data['samples_ms']) == args.repeats
            assert all(math.isfinite(v) and v > 0 for v in data['samples_ms'])
            assert abs(data['median_ms'] - statistics.median(data['samples_ms'])) < 1e-8
            if label == 'mlx_metal':
                assert data['setup_count'] == 1
            elif label == 'mlx_metal_uncached':
                assert data['setup_count'] == args.warmups + args.repeats
            elif label == 'mlx_compiled':
                assert data['setup_count'] == 1 and data['trace_count'] == 1
            rounds.append(dict(round=round_index + 1, backend=label, command=command,
                               load_average_before=load_before, load_average_after=os.getloadavg(),
                               log=logfile, result=data))
            print('{} round {}: median {:.6f} ms'.format(label, round_index + 1, data['median_ms']), flush=True)
    summary = {'metadata': metadata, 'rounds': rounds, 'backends': {}}
    for label in labels:
        samples = [v for row in rounds if row['backend'] == label for v in row['result']['samples_ms']]
        ordered = sorted(samples)
        width = rounds[0]['result']['width']
        height = rounds[0]['result']['height']
        median = statistics.median(samples)
        summary['backends'][label] = dict(samples=len(samples), width=width, height=height,
            median_ms=median, p10_ms=percentile(ordered, .1), p90_ms=percentile(ordered, .9),
            min_ms=min(samples), max_ms=max(samples), megapixels_per_second=width * height / median / 1000)
    summary['completed_utc'] = datetime.now(timezone.utc).isoformat()
    (record / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Recorded in ' + str(record), flush=True)
    print(json.dumps(summary['backends'], indent=2), flush=True)


if __name__ == '__main__':
    main()
