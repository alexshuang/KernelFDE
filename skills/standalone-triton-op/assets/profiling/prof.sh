#!/usr/bin/env bash
set -eo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: bash prof.sh [--bench-only|--benchmark] [YYYYMMDDHHMM[SS]]" >&2
    echo "       bash prof.sh --profile-only|--discard-benchmark-cache <benchmark-run-id>" >&2
    exit 2
}
action=full
case "${1:-}" in
    --bench-only|--benchmark)
        action=${1#--}
        shift
        ;;
    --profile-only|--discard-benchmark-cache)
        action=${1#--}
        run_id=${2:-}
        [[ $# -eq 2 && "$run_id" =~ ^[a-f0-9]{32}$ ]] || usage
        ;;
esac
if [[ "$action" == full || "$action" == bench-only || "$action" == benchmark ]]; then
    stamp=${1:-$(date +%Y%m%d%H%M%S)}
    [[ $# -le 1 && "$stamp" =~ ^[0-9]{12}([0-9]{2})?$ ]] || usage
fi

shopt -s nullglob globstar
# @PROFILE_ENV_EXPORTS@
profile_mode=@PROFILE_MODE@
dispatch_mode=@DISPATCH_MODE@
if [[ "$dispatch_mode" == all ]]; then
    unset TRITON_HCUTUNE_PERF_MODE TRITON_HCUTUNE_COMPILE_ONLY TRITON_HCUTUNE_CONFIGS_SHARDING
    unset KERNELFDE_GROUPED_PROFILE_CFG KERNELFDE_GROUPED_PROFILE_ROUTE
fi
extra_trace_kernels=${KERNELFDE_XPROF_EXTRA_KERNELS:-}
if [[ ( "$action" == full || "$action" == profile-only ) && -n "$extra_trace_kernels" ]] \
    && [[ ! "$extra_trace_kernels" =~ ^[a-zA-Z_][a-zA-Z_0-9]*(,[a-zA-Z_][a-zA-Z_0-9]*)*$ ]]; then
    echo "KERNELFDE_XPROF_EXTRA_KERNELS expects comma-separated kernel identifiers" >&2
    exit 2
fi
tools=()
if [[ "$action" == full || "$action" == profile-only ]]; then
    tools+=(xprof xcu)
fi

lock=.prof.lock
if ! mkdir -- "$lock"; then
    echo "Another profiling run holds $PWD/$lock" >&2
    exit 1
fi
cache_dir=
keep_cache=false
profile_output=output
xcu_dir=
xcu_tmp=
cleanup() {
    local status=$?
    if [[ "$keep_cache" == false && "${cache_dir%/*}" == "$PWD" && ! -L "$cache_dir" ]] \
        && [[ "${cache_dir##*/}" =~ ^\.triton-cache\.([a-zA-Z0-9]{6}|[a-f0-9]{32})$ ]] \
        && [[ -d "$cache_dir" && "$(cd -P -- "$cache_dir" && pwd -P)" == "$cache_dir" ]]; then
        rm -rf -- "$cache_dir"
    fi
    if [[ -n "$xcu_tmp" && "$xcu_dir" == "$xcu_tmp/kernelfde-xcu."?????? && ! -L "$xcu_dir" ]] \
        && [[ "$(cd -- "$xcu_dir" && pwd -P)" == "$xcu_dir" ]]; then
        rm -rf -- "$xcu_dir"
    fi
    rmdir -- "$lock"
    if (( status != 0 )) && [[ "$action" == profile-only ]]; then
        echo "Profiling failed for benchmark $run_id; retained benchmark output." >&2
    elif (( status != 0 )); then
        echo "Profiling failed. See $PWD/output for this run's logs." >&2
    fi
}
trap cleanup EXIT

if [[ "$action" == profile-only || "$action" == discard-benchmark-cache ]]; then
    cache_dir="$PWD/.triton-cache.$run_id"
    if [[ -L "$cache_dir" || ( -e "$cache_dir" && ! -d "$cache_dir" ) ]]; then
        echo "Expected a real benchmark cache: $cache_dir" >&2
        exit 1
    fi
    if [[ "$action" == discard-benchmark-cache ]]; then
        exit 0
    fi
    if [[ ! -d "$cache_dir" ]]; then
        echo "No benchmark cache for run $run_id" >&2
        exit 1
    fi
fi
if ! command -v python >/dev/null; then
    echo "Missing required command: python" >&2
    exit 1
fi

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

if [[ "$action" == profile-only ]]; then
    run_token="$(python profile_workspace.py resume . --run-id "$run_id" --tuning-mode "$profile_mode")"
    profile_output="${cache_dir##*/}/profile-output"
else
    run_token="$(python profile_workspace.py begin .)"
fi
profile_mode="$(python -c 'import json, sys; print(json.loads(sys.argv[1]).get("tuning_mode", sys.argv[2]))' "$run_token" "$profile_mode")"
if [[ "$profile_mode" == tuned && ( "$action" == full || "$action" == benchmark ) ]]; then
    tools+=(opt_config_cli)
fi
for tool in "${tools[@]}"; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing required command: $tool" >&2
        exit 1
    fi
done
if [[ "$action" == profile-only ]]; then
    mkdir -- "$profile_output"
fi
inputs=(inputs/*.pt)
if [[ ${#inputs[@]} -ne 1 || ! -f "${inputs[0]:-}" ]]; then
    echo "Expected exactly one selected PT in $PWD/inputs" >&2
    exit 1
fi
if [[ "$action" != profile-only ]]; then
    preserve_previous output
    preserve_previous perf_out
    mkdir -- output
    if [[ "$action" == benchmark ]]; then
        run_id="$(python -c 'import json, sys; print(json.loads(sys.argv[1])["run_id"])' "$run_token")"
        [[ "$run_id" =~ ^[a-f0-9]{32}$ ]] || usage
        cache_dir="$PWD/.triton-cache.$run_id"
        mkdir -- "$cache_dir"
    else
        cache_dir="$(mktemp -d "$PWD/.triton-cache.XXXXXX")"
    fi
fi
export TRITON_CACHE_DIR="$cache_dir"
if [[ "$profile_mode" == tuned ]]; then
    export TRITON_HCUTUNE=1
    export TRITON_PRINT_AUTOTUNING=1
else
    unset TRITON_HCUTUNE TRITON_PRINT_AUTOTUNING
fi

finish_run() {
    python profile_workspace.py finish . --token "$run_token" --environment output/profile-environment.json "$@"
}

if [[ "$action" != profile-only ]]; then
    python prof.py --bench 2>&1 | tee output/warmup.log
fi
if [[ "$action" == bench-only ]]; then
    finish_run
    exit 0
fi
if [[ "$action" == benchmark ]]; then
    if [[ "$profile_mode" == tuned ]]; then
        kernels="$(python collect_profile_artifacts.py kernels "$cache_dir")"
        python profile_environment.py export-benchmark "$cache_dir" output "$kernels" 2>&1 | tee output/benchmark-configs.log
    fi
    finish_run --tuning-mode "$profile_mode"
    keep_cache=true
    exit 0
fi

kernels=
if [[ "$profile_mode" == tuned && ( "$action" == full || "$dispatch_mode" == filtered ) ]]; then
    kernels="$(python collect_profile_artifacts.py kernels "$cache_dir")"
elif [[ "$dispatch_mode" == filtered ]]; then
    kernels="$(python profile_environment.py native-kernels "$cache_dir")"
fi
kernel_filter=()
trace_kernels=
if [[ "$dispatch_mode" == filtered ]]; then
    if [[ -z "$kernels" ]]; then
        echo "No kernels discovered during warmup; cannot run filtered profiling." >&2
        exit 1
    fi
    trace_kernels="$kernels${extra_trace_kernels:+,$extra_trace_kernels}"
    kernel_filter=(--kernels "$trace_kernels")
fi
touch "$cache_dir/xprof-start"
sections=speed_of_light,memory_workload,occupancy,memory_chart,instruction_statistics,compute_workload,scheduler_statistics,wave_state,cache_counter,util,umc_statistics,utcl2_statistics
xprof --enable-sqtt --target-cu 1 --sections "$sections" \
    --output-dir "$profile_output" "${kernel_filter[@]}" python prof.py 2>&1 | tee "$profile_output/xprof.log"
if [[ "$profile_mode" == tuned ]]; then
    if [[ "$action" == profile-only ]]; then
        python profile_environment.py collect-tuned "$cache_dir" "$profile_output" 2>&1 | tee "$profile_output/export.log"
    else
        python collect_profile_artifacts.py collect "$cache_dir" output "$kernels" 2>&1 | tee output/export.log
    fi
else
    python profile_environment.py collect-native "$cache_dir" "$profile_output" 2>&1 | tee "$profile_output/export.log"
fi

traces=("$profile_output"/**/*.perf)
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
    printf 'Exporting output/%s to %s\n' "${trace#"$profile_output/"}" "$trace_dir" | tee -a "$profile_output/xcu.log"
    xcu stats -P "$trace" -S "$stats_sections" -D "$trace_dir" -F csv \
        --sqtt-sections dispatch_summary,cu_balance,hot_inst,bubbles 2>&1 | tee -a "$profile_output/xcu.log"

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
    if [[ -e "$csv_dir/$name" || -e "$profile_output/$name" || -L "$profile_output/$name" ]]; then
        echo "XCU CSV export would overwrite output/$name" >&2
        exit 1
    fi
    destination="$csv_dir/$name"
    mkdir -p -- "${destination%/*}"
    cp -- "${xcu_sources[index]}" "$destination"
    printf 'XCU CSV %s -> output/%s\n' "${xcu_sources[index]}" "$name" | tee -a "$profile_output/xcu.log"
done
if [[ -d "$csv_dir/xcu" && ( -e "$profile_output/xcu" || -L "$profile_output/xcu" ) ]]; then
    echo "XCU CSV export would overwrite output/xcu" >&2
    exit 1
fi
cp -R -- "$csv_dir"/* "$profile_output/"

python - "$run_token" "$dispatch_mode" "$profile_mode" "$trace_kernels" "$profile_output" "${traces[@]}" <<'PY'
import json
from pathlib import Path
import sys

token, mode, tuning_mode, kernels, staging, *traces = sys.argv[1:]
output = Path(staging)
document = {
    "schema_version": 1,
    "run_id": json.loads(token)["run_id"],
    "mode": mode,
    "tuning_mode": tuning_mode,
    "kernels": list(dict.fromkeys(kernels.split(","))) if kernels else [],
    "trace_paths": [f"output/{Path(trace).relative_to(output).as_posix()}" for trace in traces],
    "dispatch_summaries": sorted(f"output/{path.name}" for path in output.glob("dispatch_summary*.csv")),
}
(output / "dispatch-coverage.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
PY

if [[ "$action" == profile-only ]]; then
    python profile_environment.py publish-profile "$profile_output"
else
    finish_run
fi
