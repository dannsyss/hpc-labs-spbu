#!/usr/bin/env python3
"""Переносимый бенчмарк OpenMPI-программы labA_07_mpi.

Устроен так же, как run_benchmarks_portable.py из ЛР1: тот же набор ключей,
те же имена выходных файлов и те же столбцы в CSV.

Форматы выходных файлов повторяют уже используемые в отчёте:

  raw_results.csv
      size,mode,procs,time_seconds

  summary_results.csv
      size,seq_time_seconds,par_<N>_time_seconds,speedup_<N>,efficiency_<N>,...

  measurements.csv / summary.csv
      те же данные под именами, которые читает
      OpenMPI_Report/results/prepare_graphs.py (записываются с --report-dir).

Требуется python3 и компилятор-обёртка OpenMPI (mpicxx).

Количество процессов задаётся одним из способов:

    --procs auto          подобрать набор по числу CPU (по умолчанию)
    --procs all           все значения от 1 до числа CPU
    --procs 1 2 4 8 10    перечисление
    --procs 1,2,4,8,10    перечисление через запятую
    --procs 1-10          диапазон
    --procs 1-10:2        диапазон с шагом
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_SIZES = [100, 250, 500, 1000, 1500]
DEFAULT_OPTIMIZATION = "O2"
OPTIMIZATIONS = ["O0", "O1", "O2", "O3", "Ofast"]

TIME_RE = re.compile(
    r"TIME_SECONDS=([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)


# --------------------------------------------------
# Определение окружения
# --------------------------------------------------

def detect_cpu_count():
    """Число доступных логических процессоров."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def detect_default_procs(cpu_count):
    """Набор процессов, который используется в режиме auto.

    Кандидаты: 1, 2, 4, 8 и все логические CPU.
    Значения больше числа CPU отбрасываются.
    """
    candidates = {1, 2, 4, 8, cpu_count}
    return sorted(p for p in candidates if 1 <= p <= cpu_count)


def parse_proc_spec(values, cpu_count):
    """Разбирает спецификацию количества процессов.

    Поддерживаются формы:

        auto                  автоматический набор по числу CPU
        all                   все значения от 1 до числа CPU
        1 2 4 8 10            перечисление через пробел
        1,2,4,8,10            перечисление через запятую
        1-10                  диапазон включительно
        1-10:2                диапазон с шагом 2
        1,2,4,8,10-12         смешанная запись

    Возвращает отсортированный список уникальных значений.
    """
    if values is None:
        return detect_default_procs(cpu_count)

    tokens = []
    for value in values:
        tokens.extend(part for part in str(value).replace(",", " ").split() if part)

    if not tokens:
        return detect_default_procs(cpu_count)

    auto_requested = [t for t in tokens if t.lower() == "auto"]

    if auto_requested:
        if len(tokens) > 1:
            raise ValueError(
                "Ключевое слово 'auto' нельзя сочетать с другими значениями"
            )
        return detect_default_procs(cpu_count)

    result = set()

    for token in tokens:
        lowered = token.lower()

        if lowered == "all":
            result.update(range(1, cpu_count + 1))
            continue

        if "-" in token:
            bounds, _, step_text = token.partition(":")
            low_text, _, high_text = bounds.partition("-")

            try:
                low = int(low_text)
                high = int(high_text) if high_text else cpu_count
                step = int(step_text) if step_text else 1
            except ValueError:
                raise ValueError(f"Некорректный диапазон процессов: {token}")

            if step < 1:
                raise ValueError(f"Шаг диапазона должен быть >= 1: {token}")
            if low < 1 or high < low:
                raise ValueError(f"Некорректный диапазон процессов: {token}")

            result.update(range(low, high + 1, step))
            continue

        try:
            proc_count = int(token)
        except ValueError:
            raise ValueError(f"Некорректное количество процессов: {token}")

        if proc_count < 1:
            raise ValueError(
                f"Количество процессов должно быть положительным: {proc_count}"
            )

        result.add(proc_count)

    if not result:
        raise ValueError("Не удалось разобрать список процессов")

    return sorted(result)


def detect_mpicxx(explicit=None):
    """Возвращает путь к компилятору-обёртке OpenMPI."""
    if explicit:
        if shutil.which(explicit.split()[0]) is None:
            raise RuntimeError(f"Компилятор не найден: {explicit}")
        return explicit

    if os.environ.get("MPICXX") and shutil.which(os.environ["MPICXX"].split()[0]):
        return os.environ["MPICXX"]

    for candidate in ("mpicxx", "mpiCC", "mpic++"):
        if shutil.which(candidate):
            return candidate

    raise RuntimeError(
        "Компилятор-обёртка OpenMPI не найдена.\n"
        "  macOS:  brew install open-mpi\n"
        "  Ubuntu: sudo apt install openmpi-bin libopenmpi-dev"
    )


def detect_mpirun(explicit=None):
    """Возвращает путь к устройству запуска OpenMPI."""
    if explicit:
        if shutil.which(explicit.split()[0]) is None:
            raise RuntimeError(f"mpirun не найден: {explicit}")
        return explicit

    for candidate in ("mpirun", "mpiexec"):
        if shutil.which(candidate):
            return candidate

    raise RuntimeError(
        "mpirun (mpiexec) не найден.\n"
        "  macOS:  brew install open-mpi\n"
        "  Ubuntu: sudo apt install openmpi-bin libopenmpi-dev"
    )


# --------------------------------------------------
# Сборка и запуск
# --------------------------------------------------

def compile_program(mpicxx, source, executable, optimization):
    command = [
        *mpicxx.split(),
        "-std=c++17",
        f"-{optimization}",
        str(source),
        "-o",
        str(executable),
    ]

    print("\nКомпиляция:")
    print(" ".join(command))

    subprocess.run(command, check=True)


def invoke(mpirun, executable, mode, size, procs):
    """Один запуск программы. Возвращает вывод; ошибки — исключением."""
    env = os.environ.copy()
    # Разрешаем переподписку и запуск от root (контейнеры, CI).
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

    result = subprocess.run(
        [
            *mpirun.split(),
            "-np", str(procs),
            "--oversubscribe",
            str(executable),
            mode,
            str(size),
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    output = result.stdout + result.stderr

    if result.returncode != 0:
        raise RuntimeError(
            f"Ошибка запуска: mode={mode}, size={size}, procs={procs}\n"
            f"{output.strip()}"
        )

    return output


def run_check(mpirun, executable, size, procs):
    """Проверка совпадения последовательного и параллельного результата.

    Режим check не печатает TIME_SECONDS, поэтому время здесь не извлекаем.
    """
    print(f"\nПроверка корректности: размер {size}, процессов {procs}")

    output = invoke(mpirun, executable, "check", size, procs)
    print(output.strip())

    if "не совпадают" in output:
        raise RuntimeError(
            f"Результаты не совпадают для размера {size} "
            f"при {procs} процессах"
        )


def measure(mpirun, executable, mode, size, procs, repeats):
    """Возвращает минимальное время из нескольких запусков."""
    times = []

    for attempt in range(repeats):
        output = invoke(mpirun, executable, mode, size, procs)

        match = TIME_RE.search(output)

        if not match:
            raise RuntimeError(
                "В выводе программы не найден TIME_SECONDS.\n"
                f"Получено:\n{output.strip()}"
            )

        elapsed = float(match.group(1))
        times.append(elapsed)
        print(f"  запуск {attempt + 1}/{repeats}: {elapsed:.6f} с")

    best = min(times)

    if repeats > 1:
        print(f"  минимум: {best:.6f} с")

    return best


# --------------------------------------------------
# Запись результатов
# --------------------------------------------------

def write_raw_csv(path, rows):
    """size,mode,procs,time_seconds — только числа, без текста."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["size", "mode", "procs", "time_seconds"])

        for row in rows:
            writer.writerow([
                row["size"],
                row["mode"],
                row["procs"],
                f"{row['time_seconds']:.8g}",
            ])


def summary_fields(procs):
    fields = ["size", "seq_time_seconds"]

    for proc_count in procs:
        fields.extend([
            f"par_{proc_count}_time_seconds",
            f"speedup_{proc_count}",
            f"efficiency_{proc_count}",
        ])

    return fields


def summary_rows(sizes, procs, seq_times, par_times):
    for size in sizes:
        seq_time = seq_times[size]
        row = {"size": size, "seq_time_seconds": f"{seq_time:.8f}"}

        for proc_count in procs:
            par_time = par_times[(size, proc_count)]
            speedup = seq_time / par_time
            efficiency = speedup / proc_count

            row[f"par_{proc_count}_time_seconds"] = f"{par_time:.8f}"
            row[f"speedup_{proc_count}"] = f"{speedup:.6f}"
            row[f"efficiency_{proc_count}"] = f"{efficiency:.6f}"

        yield row


def write_summary_csv(path, sizes, procs, seq_times, par_times):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields(procs))
        writer.writeheader()
        writer.writerows(summary_rows(sizes, procs, seq_times, par_times))


# --------------------------------------------------
# main
# --------------------------------------------------

def ask_proc_spec(cpu_count):
    """Интерактивно спрашивает, как задать количество процессов.

    Возвращает строку спецификации для parse_proc_spec
    либо None, если пользователь выбрал автоопределение.
    """
    default_spec = " ".join(str(p) for p in detect_default_procs(cpu_count))

    print()
    print("=" * 60)
    print("КАК ЗАДАТЬ КОЛИЧЕСТВО ПРОЦЕССОВ OpenMPI?")
    print("=" * 60)
    print(f"  Обнаружено логических процессоров: {cpu_count}")
    print()
    print("  1) Автоматически (по числу ядер)")
    print(f"     -> {default_spec}")
    print("  2) Ввести вручную (например: 1, 2, 4, 8, 10)")
    print("  3) Все значения от 1 до числа ядер")
    print()

    while True:
        try:
            answer = input("Выбор [1/2/3, по умолчанию 1]: ").strip()
        except EOFError:
            print("\nВвод недоступен, используется автоматический режим.")
            return None

        if answer in ("", "1"):
            print(f"Выбрано: автоматически -> {default_spec}")
            return None

        if answer == "3":
            print(f"Выбрано: все значения 1..{cpu_count}")
            return "all"

        if answer == "2":
            try:
                raw = input(
                    "Введите количество процессов "
                    "(например '1,2,4,8,10' или '1-10'): "
                ).strip()
            except EOFError:
                print("\nВвод недоступен, используется автоматический режим.")
                return None

            if not raw:
                print("Пустой ввод, используется автоматический режим.")
                return None

            return raw

        print("Пожалуйста, введите 1, 2 или 3.")


def main():
    parser = argparse.ArgumentParser(
        description="Бенчмарк OpenMPI-версии labA_07_mpi (Linux и macOS)",
    )

    parser.add_argument(
        "--source", default="labA_07_mpi.cpp",
        help="Исходный C++ файл (по умолчанию labA_07_mpi.cpp)",
    )
    parser.add_argument(
        "--compiler", "--mpicxx", dest="compiler", default=None,
        help="Компилятор-обёртка OpenMPI: mpicxx, mpic++ (по умолчанию сам)",
    )
    parser.add_argument(
        "--mpirun", default=None,
        help="Устройство запуска OpenMPI: mpirun, mpiexec (по умолчанию сам)",
    )
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=DEFAULT_SIZES,
        help="Размеры матриц",
    )
    parser.add_argument(
        "--procs", nargs="+", default=None,
        metavar="SPEC",
        help=(
            "Количество процессов: 'auto' (по числу CPU), 'all' (1..CPU), "
            "список '1 2 4 8 10' или '1,2,4,8,10', "
            "диапазон '1-10' или '1-10:2'. "
            "Без этого флага скрипт спросит в интерактивном режиме"
        ),
    )
    parser.add_argument(
        "--no-ask", action="store_true",
        help=(
            "Не задавать вопросы: если --procs не указан, "
            "использовать автоматический режим"
        ),
    )
    parser.add_argument(
        "--optimization", choices=OPTIMIZATIONS,
        default=DEFAULT_OPTIMIZATION, help="Уровень оптимизации",
    )
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="Повторов на измерение; берётся минимум (по умолчанию 1)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Каталог для результатов",
    )
    parser.add_argument(
        "--report-dir", default=None,
        help=(
            "Дополнительно записать measurements.csv и summary.csv "
            "в указанный каталог (для OpenMPI_Report/results)"
        ),
    )

    args = parser.parse_args()

    if any(size <= 0 for size in args.sizes):
        parser.error("Размеры матриц должны быть положительными")

    if args.repeats < 1:
        parser.error("Число повторов должно быть не меньше 1")

    cpu_count = detect_cpu_count()

    proc_spec = args.procs

    if proc_spec is None:
        if args.no_ask or not sys.stdin.isatty():
            proc_spec = None
        else:
            answer = ask_proc_spec(cpu_count)
            proc_spec = [answer] if answer else None

    try:
        procs = parse_proc_spec(proc_spec, cpu_count)
    except ValueError as error:
        parser.error(str(error))

    if not procs:
        parser.error("Не удалось определить число процессов")

    too_many = [p for p in procs if p > cpu_count]

    if too_many:
        print(
            f"Предупреждение: процессов {too_many} больше, "
            f"чем логических CPU ({cpu_count}).",
            file=sys.stderr,
        )

    source = Path(args.source).resolve()

    if not source.is_file():
        parser.error(f"Исходный файл не найден: {source}")

    mpicxx = detect_mpicxx(args.compiler)
    mpirun = detect_mpirun(args.mpirun)

    opt_suffix = args.optimization
    output_dir = Path(
        args.output or f"benchmark_results_{opt_suffix}_{sys.platform}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    executable = (output_dir / "labA_07_mpi").resolve()
    raw_path = output_dir / "raw_results.csv"
    summary_path = output_dir / "summary_results.csv"

    print("=" * 40)
    print("OpenMPI BENCHMARK")
    print("=" * 40)
    print(f"Платформа: {sys.platform}")
    print(f"Компилятор: {mpicxx}")
    print(f"Запуск: {mpirun}")
    print(f"Оптимизация: -{args.optimization}")
    print(f"Логических CPU: {cpu_count}")
    print(f"Процессы: {procs}")
    print(f"Размеры матриц: {args.sizes}")
    print(f"Повторов на измерение: {args.repeats}")
    print(f"Результаты: {output_dir.resolve()}")
    print("=" * 40)

    compile_program(mpicxx, source, executable, args.optimization)

    raw_rows = []
    seq_times = {}
    par_times = {}

    max_procs = max(procs)

    for size in args.sizes:
        print(f"\n{'=' * 40}")
        print(f"РАЗМЕР МАТРИЦЫ: {size}x{size}")
        print(f"{'=' * 40}")

        run_check(mpirun, executable, size, max_procs)

        print("\nПоследовательная версия...")
        seq_time = measure(mpirun, executable, "seq", size, 1, args.repeats)
        seq_times[size] = seq_time
        raw_rows.append({
            "size": size, "mode": "seq",
            "procs": 1, "time_seconds": seq_time,
        })

        for proc_count in procs:
            print(f"\nПараллельная версия: {proc_count} процессов...")
            par_time = measure(
                mpirun, executable, "par", size, proc_count, args.repeats
            )
            par_times[(size, proc_count)] = par_time
            raw_rows.append({
                "size": size, "mode": "par",
                "procs": proc_count, "time_seconds": par_time,
            })

    write_raw_csv(raw_path, raw_rows)
    write_summary_csv(summary_path, args.sizes, procs, seq_times, par_times)

    print("\nТестирование завершено.")
    print(f"Исходные результаты: {raw_path.resolve()}")
    print(f"Сводная таблица: {summary_path.resolve()}")

    if args.report_dir:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

        measurements = report_dir / "measurements.csv"
        summary = report_dir / "summary.csv"

        shutil.copyfile(raw_path, measurements)
        shutil.copyfile(summary_path, summary)

        print(f"Для отчёта: {measurements.resolve()}")
        print(f"Для отчёта: {summary.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, RuntimeError, OSError) as error:
        print(f"\nОШИБКА: {error}", file=sys.stderr)
        sys.exit(1)
