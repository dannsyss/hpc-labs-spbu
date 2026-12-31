#!/usr/bin/env bash
# Сбор информации о программно-аппаратной конфигурации для отчёта по ЛР2.
# Результат пишется в system_info.txt.

set -u

OUT="system_info.txt"

echo "========================================"  > "$OUT"
echo "SYSTEM INFORMATION"                       >> "$OUT"
echo "========================================"  >> "$OUT"
echo "Date: $(date)"                              >> "$OUT"
echo "Hostname: $(hostname)"                      >> "$OUT"
echo "OS: $(uname -s)"                            >> "$OUT"
echo "Kernel: $(uname -r)"                        >> "$OUT"
echo "Architecture: $(uname -m)"                  >> "$OUT"

echo ""                                            >> "$OUT"
echo "========================================"   >> "$OUT"
echo "OPERATING SYSTEM"                            >> "$OUT"
echo "========================================"   >> "$OUT"
if [[ "$(uname -s)" == "Darwin" ]]; then
    sw_vers                                        >> "$OUT"
else
    (cat /etc/os-release 2>/dev/null || true)      >> "$OUT"
fi

echo ""                                            >> "$OUT"
echo "========================================"   >> "$OUT"
echo "CPU"                                         >> "$OUT"
echo "========================================"   >> "$OUT"
if [[ "$(uname -s)" == "Darwin" ]]; then
    sysctl -n machdep.cpu.brand_string 2>/dev/null  >> "$OUT" || true
    echo "Logical CPUs: $(sysctl -n hw.logicalcpu)" >> "$OUT"
    sysctl -n hw.perflevel0.logicalcpu 2>/dev/null \
        | sed 's/^/Performance cores: /'           >> "$OUT" || true
    sysctl -n hw.perflevel1.logicalcpu 2>/dev/null \
        | sed 's/^/Efficiency cores: /'            >> "$OUT" || true
else
    lscpu                                           >> "$OUT" 2>/dev/null || true
    echo "Logical CPUs: $(nproc)"                   >> "$OUT"
fi

echo ""                                            >> "$OUT"
echo "========================================"   >> "$OUT"
echo "MEMORY"                                      >> "$OUT"
echo "========================================"   >> "$OUT"
if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "RAM: $(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 )) GiB" >> "$OUT"
else
    free -h                                        >> "$OUT" 2>/dev/null || true
fi

echo ""                                            >> "$OUT"
echo "========================================"   >> "$OUT"
echo "OpenMPI"                                    >> "$OUT"
echo "========================================"   >> "$OUT"
if command -v mpicxx >/dev/null 2>&1; then
    echo "mpicxx: $(command -v mpicxx)"            >> "$OUT"
    mpicxx --showme:version                        >> "$OUT" 2>/dev/null || true
    mpicxx --version 2>/dev/null | head -2         >> "$OUT" || true
else
    echo "mpicxx: not found"                       >> "$OUT"
fi
if command -v mpirun >/dev/null 2>&1; then
    echo "mpirun: $(command -v mpirun)"            >> "$OUT"
    mpirun --version 2>/dev/null | head -3         >> "$OUT" || true
else
    echo "mpirun: not found"                       >> "$OUT"
fi

echo ""                                            >> "$OUT"
echo "========================================"   >> "$OUT"
echo "END"                                         >> "$OUT"
echo "========================================"   >> "$OUT"

echo "Сохранено в $OUT"
