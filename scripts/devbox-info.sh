#!/usr/bin/env bash

# ---------- 通用工具函数 ----------

update_min_int() {
    local var_name="$1"
    local val="$2"
    local cur="${!var_name}"
    # 跳过空值或非非负整数
    [[ -z "$val" || ! "$val" =~ ^[0-9]+$ ]] && return
    if [[ -z "$cur" || "$val" -lt "$cur" ]]; then
        printf -v "$var_name" '%s' "$val"
    fi
}

update_min_float() {
    local var_name="$1"
    local val="$2"
    local cur="${!var_name}"
    # 跳过空值或非法正数
    [[ -z "$val" || ! "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]] && return
    if ! LC_ALL=C awk -v v="$val" 'BEGIN { exit !(v > 0) }'; then
        return
    fi
    if [[ -z "$cur" ]] || LC_ALL=C awk -v a="$val" -v b="$cur" 'BEGIN { exit !(a < b) }'; then
        printf -v "$var_name" '%s' "$val"
    fi
}

count_cpuset_list() {
    local spec="$1"
    spec="${spec//[[:space:]]/}"
    [[ -z "$spec" ]] && return

    LC_ALL=C awk -v s="$spec" '
        BEGIN {
            n = split(s, parts, ",")
            total = 0
            for (i = 1; i <= n; i++) {
                p = parts[i]
                if (p ~ /^[0-9]+-[0-9]+$/) {
                    split(p, r, "-")
                    if (r[2] + 0 < r[1] + 0) exit 1
                    total += (r[2] - r[1] + 1)
                } else if (p ~ /^[0-9]+$/) {
                    total += 1
                } else {
                    exit 1
                }
            }
            if (total > 0) print total
        }
    '
}

format_cpu_cores() {
    local val="$1"
    LC_ALL=C awk -v v="$val" '
        BEGIN {
            s = sprintf("%.2f", v + 0)
            sub(/\.?0+$/, "", s)
            print s
        }
    '
}

# ---------- 内存限制（GB） ----------

get_memory_limit_gb() {
    # 统一用这个变量存“当前已知最小限制（GB）”
    local memorylimit_gb=""

    # cgroup v1
    local cgroup_v1="/sys/fs/cgroup/memory/memory.limit_in_bytes"
    if [[ -r "$cgroup_v1" ]]; then
        local v1_bytes
        v1_bytes=$(<"$cgroup_v1")
        # cgroup v1 的 "无限大" 通常是 9223372036854771712 之类的超大值，直接忽略
        if [[ "$v1_bytes" =~ ^[0-9]+$ ]] && (( v1_bytes < 9000000000000000000 )); then
            update_min_int memorylimit_gb "$(( v1_bytes / 1024 / 1024 / 1024 ))"
        fi
    fi

    # cgroup v2
    local cgroup_v2="/sys/fs/cgroup/memory.max"
    if [[ -r "$cgroup_v2" ]]; then
        local v2_raw
        v2_raw=$(<"$cgroup_v2")
        # v2 里 “max” 表示无限制
        if [[ "$v2_raw" =~ ^[0-9]+$ ]] && (( v2_raw < 9000000000000000000 )); then
            update_min_int memorylimit_gb "$(( v2_raw / 1024 / 1024 / 1024 ))"
        fi
    fi

    # 物理内存
    local meminfo="/proc/meminfo"
    if [[ -r "$meminfo" ]]; then
        # 这里用 MemTotal 更像“真实物理内存容量”
        local hw_kb
        hw_kb=$(awk '/^MemTotal:/ {print $2}' "$meminfo")
        if [[ "$hw_kb" =~ ^[0-9]+$ ]]; then
            update_min_int memorylimit_gb "$(( hw_kb / 1024 / 1024 ))"
        fi
    fi

    printf '%s' "$memorylimit_gb"
}

# ---------- CPU 可用核数 ----------

get_cpu_limit_cores() {
    local cpulimit_cores=""

    # cgroup v1 CFS quota/period
    local v1_dir
    for v1_dir in /sys/fs/cgroup/cpu /sys/fs/cgroup/cpu,cpuacct; do
        local quota_file="$v1_dir/cpu.cfs_quota_us"
        local period_file="$v1_dir/cpu.cfs_period_us"
        if [[ -r "$quota_file" && -r "$period_file" ]]; then
            local quota period
            quota=$(<"$quota_file")
            period=$(<"$period_file")
            if [[ "$quota" =~ ^[0-9]+$ && "$period" =~ ^[0-9]+$ ]] && (( quota > 0 && period > 0 )); then
                local v1_cores
                v1_cores=$(LC_ALL=C awk -v q="$quota" -v p="$period" 'BEGIN { printf "%.6f", q / p }')
                update_min_float cpulimit_cores "$v1_cores"
            fi
            break
        fi
    done

    # cgroup v2 cpu.max
    local v2_cpu_max="/sys/fs/cgroup/cpu.max"
    if [[ -r "$v2_cpu_max" ]]; then
        local v2_quota v2_period
        read -r v2_quota v2_period < "$v2_cpu_max"
        if [[ "$v2_quota" =~ ^[0-9]+$ && "$v2_period" =~ ^[0-9]+$ ]] && (( v2_quota > 0 && v2_period > 0 )); then
            local v2_cores
            v2_cores=$(LC_ALL=C awk -v q="$v2_quota" -v p="$v2_period" 'BEGIN { printf "%.6f", q / p }')
            update_min_float cpulimit_cores "$v2_cores"
        fi
    fi

    # cgroup cpuset (v2 effective / v2 cpus / v1 cpus)
    local cpuset_file
    for cpuset_file in /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/cpuset.cpus /sys/fs/cgroup/cpuset/cpuset.cpus; do
        if [[ -r "$cpuset_file" ]]; then
            local cpuset_raw cpuset_cnt
            cpuset_raw=$(<"$cpuset_file")
            cpuset_cnt=$(count_cpuset_list "$cpuset_raw")
            if [[ -n "$cpuset_cnt" ]]; then
                update_min_float cpulimit_cores "$cpuset_cnt"
            fi
        fi
    done

    # 当前进程可用逻辑核数（受 sched_getaffinity 限制）或 /proc/cpuinfo
    if command -v nproc >/dev/null 2>&1; then
        local nproc_cnt
        nproc_cnt=$(nproc 2>/dev/null)
        update_min_float cpulimit_cores "$nproc_cnt"
    elif [[ -r /proc/cpuinfo ]]; then
        local cpuinfo_cnt
        cpuinfo_cnt=$(awk '/^processor[[:space:]]*:/ {c++} END {print c+0}' /proc/cpuinfo)
        update_min_float cpulimit_cores "$cpuinfo_cnt"
    fi

    if [[ -n "$cpulimit_cores" ]]; then
        format_cpu_cores "$cpulimit_cores"
    fi
}

# ---------- CPU 型号 ----------

get_cpu_model() {
    local model=""

    # 优先从 /proc/cpuinfo 读取（兼容 x86 的 model name 及部分 ARM/MIPS 字段）
    if [[ -r /proc/cpuinfo ]]; then
        model=$(LC_ALL=C awk -F':' '
            function trim(s) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
                return s
            }
            BEGIN { m = ""; h = ""; cm = "" }
            /^[[:space:]]*model name[[:space:]]*:/ && m == "" { m = trim(substr($0, index($0, ":") + 1)) }
            /^[[:space:]]*cpu model[[:space:]]*:/ && cm == "" { cm = trim(substr($0, index($0, ":") + 1)) }
            /^[[:space:]]*Hardware[[:space:]]*:/ && h == "" { h = trim(substr($0, index($0, ":") + 1)) }
            END {
                if (m != "") print m
                else if (cm != "") print cm
                else if (h != "") print h
            }
        ' /proc/cpuinfo)
    fi

    # 回退到 lscpu（如部分 ARM64 机器的 /proc/cpuinfo 无 model name）
    if [[ -z "$model" ]] && command -v lscpu >/dev/null 2>&1; then
        model=$(LC_ALL=C lscpu 2>/dev/null | LC_ALL=C awk -F':' '
            /^[[:space:]]*Model name[[:space:]]*:/ {
                v = substr($0, index($0, ":") + 1)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
                if (v != "" && v != "-") {
                    print v
                    exit
                }
            }
        ')
    fi

    printf '%s' "$model"
}

# ---------- 输出 ----------

cpu_model=$(get_cpu_model)
cpu_cores=$(get_cpu_limit_cores)
memorylimit_gb=$(get_memory_limit_gb)

if [[ -n "$cpu_model" ]]; then
    echo "CPU Model: ${cpu_model}"
else
    echo "CPU Model: unknown"
fi

if [[ -n "$cpu_cores" ]]; then
    echo "CPU: ${cpu_cores} cores"
else
    echo "CPU: unlimited"
fi

if [[ -n "$memorylimit_gb" ]]; then
    echo "Memory: ${memorylimit_gb} GB"
else
    echo "Memory: unlimited"
fi
