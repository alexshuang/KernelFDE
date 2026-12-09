#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

bench_only=false
if [[ "${1:-}" == --bench-only ]]; then
    bench_only=true
    shift
fi
stamp=${1:-$(date +%Y%m%d%H%M%S)}
if [[ $# -gt 1 || ! "$stamp" =~ ^[0-9]{12}([0-9]{2})?$ ]]; then
    echo "Usage: bash prof.sh [--bench-only] [YYYYMMDDHHMM[SS]]" >&2
    exit 2
fi

shopt -s nullglob globstar
# @PROFILE_ENV_EXPORTS@
extra_trace_kernels=${KERNELFDE_XPROF_EXTRA_KERNELS:-}
if [[ "$bench_only" == false && -n "$extra_trace_kernels" ]] \
    && [[ ! "$extra_trace_kernels" =~ ^[a-zA-Z_][a-zA-Z_0-9]*(,[a-zA-Z_][a-zA-Z_0-9]*)*$ ]]; then
    echo "KERNELFDE_XPROF_EXTRA_KERNELS expects comma-separated kernel identifiers" >&2
    exit 2
fi
tools=(python)
if [[ "$bench_only" == false ]]; then
    tools+=(xprof xcu opt_config_cli)
fi
for tool in "${tools[@]}"; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing required command: $tool" >&2
        exit 1
    fi
done

lock=.prof.lock
if ! mkdir -- "$lock"; then
    echo "Another profiling run holds $PWD/$lock" >&2
    exit 1
fi
cache_dir=
xcu_dir=
xcu_tmp=
cleanup() {
    local status=$?
    if [[ "$cache_dir" == "$PWD/.triton-cache."?????? ]]; then
        rm -rf -- "$cache_dir"
    fi
    if [[ -n "$xcu_tmp" && "$xcu_dir" == "$xcu_tmp/kernelfde-xcu."?????? && ! -L "$xcu_dir" ]] \
        && [[ "$(cd -- "$xcu_dir" && pwd -P)" == "$xcu_dir" ]]; then
        rm -rf -- "$xcu_dir"
    fi
    rmdir -- "$lock"
    if (( status != 0 )); then
        echo "Profiling failed. See $PWD/output for this run's logs." >&2
    fi
}
trap cleanup EXIT

for directory in output perf_out; do
    if [[ -L "$directory" || ( -e "$directory" && ! -d "$directory" ) ]]; then
        echo "Expected a real $directory directory in $PWD" >&2
        exit 1
    fi
done

preserve_previous() {
    local directory=$1 previous="${1}_${stamp}" sequence=0
    if [[ ! -d "$directory" ]]; then
        return 0
    fi
    while [[ -e "$previous" || -L "$previous" ]]; do
        sequence=$((sequence + 1))
        printf -v previous '%s_%s-%02d' "$directory" "$stamp" "$sequence"
    done
    mv -- "$directory" "$previous"
}

run_token="$(python profile_workspace.py begin .)"
inputs=(inputs/*.pt)
if [[ ${#inputs[@]} -ne 1 || ! -f "${inputs[0]:-}" ]]; then
    echo "Expected exactly one selected PT in $PWD/inputs" >&2
    exit 1
fi
preserve_previous output
preserve_previous perf_out
mkdir -- output
cache_dir="$(mktemp -d "$PWD/.triton-cache.XXXXXX")"
export TRITON_CACHE_DIR="$cache_dir"
export TRITON_HCUTUNE=1
export TRITON_PRINT_AUTOTUNING=1

finish_run() {
    python profile_workspace.py finish . --token "$run_token" --environment output/profile-environment.json
}

python prof.py --bench 2>&1 | tee output/warmup.log
if [[ "$bench_only" == true ]]; then
    finish_run
    exit 0
fi

kernels="$(python collect_profile_artifacts.py kernels "$cache_dir")"
trace_kernels="$kernels${extra_trace_kernels:+,$extra_trace_kernels}"
touch "$cache_dir/xprof-start"
sections=speed_of_light,memory_workload,occupancy,memory_chart,instruction_statistics,compute_workload,scheduler_statistics,wave_state,cache_counter,util,umc_statistics,utcl2_statistics
xprof --enable-sqtt --target-cu 1 --sections "$sections" \
    --output-dir output --kernels "$trace_kernels" python prof.py 2>&1 | tee output/xprof.log
python collect_profile_artifacts.py collect "$cache_dir" output "$kernels" 2>&1 | tee output/export.log

traces=(output/**/*.perf)
if [[ ${#traces[@]} -eq 0 ]]; then
    echo "No current xprof .perf files found in $PWD/output" >&2
    exit 1
fi
stats_sections=speed_of_light,memory_workload,memory_chart,compute_workload,wave_state,occupancy,instruction_statistics,scheduler_statistics,launch_statistics
xcu_tmp="$(cd -- /tmp && pwd -P)"
xcu_dir="$(mktemp -d "$xcu_tmp/kernelfde-xcu.XXXXXX")"
declare -a xcu_sources=() xcu_names=() xcu_suffixes=()
declare -A xcu_counts=()

queue_xcu_csv() {
    local source=$1 name=$2 suffix=$3
    if [[ ! -f "$source" || -L "$source" ]]; then
        echo "Expected a regular XCU CSV file: $source" >&2
        exit 1
    fi
    local count=${xcu_counts["$name"]:-0}
    xcu_counts["$name"]=$((count + 1))
    xcu_sources+=("$source")
    xcu_names+=("$name")
    xcu_suffixes+=("$suffix")
}

trace_index=0
for trace in "${traces[@]}"; do
    if [[ ! -f "$trace" || -L "$trace" ]]; then
        echo "Expected a regular trace file: $trace" >&2
        exit 1
    fi
    trace_index=$((trace_index + 1))
    trace_dir="$xcu_dir/trace$trace_index"
    mkdir -- "$trace_dir"
    printf 'Exporting %s to %s\n' "$trace" "$trace_dir" | tee -a output/xcu.log
    xcu stats -P "$trace" -S "$stats_sections" -D "$trace_dir" -F csv 2>&1 | tee -a output/xcu.log

    result_index=0
    has_metrics=false
    for result in "$trace_dir"/*_results; do
        if [[ ! -d "$result" || -L "$result" ]]; then
            echo "Expected a real XCU result directory: $result" >&2
            exit 1
        fi
        result_index=$((result_index + 1))
        suffix="trace${trace_index}_result${result_index}"
        if [[ -e "$result/dispatch_summary.csv" || -L "$result/dispatch_summary.csv" ]]; then
            queue_xcu_csv "$result/dispatch_summary.csv" dispatch_summary.csv "$suffix"
        fi
        for csv in "$result"/dispatch_*/metrics/*.csv; do
            dispatch_dir=${csv%/metrics/*}
            if [[ -L "$dispatch_dir" || -L "$dispatch_dir/metrics" ]] \
                || [[ ! "${dispatch_dir##*/}" =~ ^dispatch_([0-9]+)_(.+)$ ]]; then
                echo "Invalid XCU dispatch directory: $dispatch_dir" >&2
                exit 1
            fi
            dispatch_id=${BASH_REMATCH[1]}
            kernel_name=${BASH_REMATCH[2]}
            queue_xcu_csv "$csv" "${kernel_name}_metrics_${csv##*/}" "${suffix}_dispatch${dispatch_id}"
            has_metrics=true
        done
    done
    if [[ "$has_metrics" != true ]]; then
        echo "No XCU dispatch metrics CSV files found for $trace" >&2
        exit 1
    fi
done

# Resolve collision names and prepare every file before writing anything to output/.
csv_dir="$xcu_dir/csv"
mkdir -- "$csv_dir"
for index in "${!xcu_sources[@]}"; do
    name=${xcu_names[index]}
    if [[ "${xcu_counts["$name"]}" -gt 1 ]]; then
        name="${name%.csv}_${xcu_suffixes[index]}.csv"
    fi
    if [[ -e "$csv_dir/$name" || -e "output/$name" || -L "output/$name" ]]; then
        echo "XCU CSV export would overwrite output/$name" >&2
        exit 1
    fi
    cp -- "${xcu_sources[index]}" "$csv_dir/$name"
    printf 'XCU CSV %s -> output/%s\n' "${xcu_sources[index]}" "$name" | tee -a output/xcu.log
done
cp -- "$csv_dir"/*.csv output/

finish_run
