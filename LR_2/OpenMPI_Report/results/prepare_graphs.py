import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).parent

MEASUREMENTS_FILE = RESULTS_DIR / "measurements.csv"
SUMMARY_FILE = RESULTS_DIR / "summary.csv"

# Число производительных ядер целевой машины (Intel Xeon E-2224G: 4 ядра).
# При p > PHYSICAL_CORES возникает переподписка, поэтому такие измерения
# не используются для оценки доли параллельной части в модели Амдала,
# но остаются на графиках как отдельные точки.
PHYSICAL_CORES = 4


def read_csv(path):
    """Читает CSV и проверяет, что в строках нет лишних полей.

    Частая ошибка -- файл записан в русской локали, и число выглядит как
    "0,0043". Тогда csv.DictReader видит лишнее поле, а time_seconds
    превращается в "0", что приводит к непонятному ZeroDivisionError.
    """
    with path.open(newline="") as file:
        rows = []

        for line_no, row in enumerate(csv.DictReader(file), start=2):
            extra = row.get(None)

            if extra:
                raise ValueError(
                    f"{path.name}, строка {line_no}: лишние поля {extra}. "
                    "Похоже, числа записаны с десятичной запятой "
                    "(0,0043 вместо 0.0043). Перезапишите CSV "
                    "с LC_ALL=C (см. run_benchmarks_mpi.sh)."
                )

            rows.append(row)

    return rows


def to_float(value, field, row):
    """Переводит поле в float, объясняя, что именно не так."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Не удалось разобрать {field}={value!r} в строке {row}"
        ) from None


def amdahl_speedup(procs, p_fraction):
    """Ускорение по закону Амдала для заданной доли параллельной части."""
    return 1.0 / ((1.0 - p_fraction) + p_fraction / procs)


def estimate_parallel_fraction(points):
    """Оценка доли параллельной части P методом наименьших квадратов.

    points -- список пар (число процессов, измеренное ускорение).
    Минимизируется сумма квадратов отклонений измеренного ускорения
    от модели Амдала по всем доступным значениям p.
    """
    def squared_error(p_fraction):
        return sum(
            (measured - amdahl_speedup(procs, p_fraction)) ** 2
            for procs, measured in points
        )

    # Грубый поиск на [0, 1], затем уточнение вблизи найденного минимума.
    best = min((i / 10000 for i in range(10001)), key=squared_error)
    low = max(0.0, best - 0.0001)
    high = min(1.0, best + 0.0001)
    refined = [low + (high - low) * i / 1000 for i in range(1001)]
    return min(refined, key=squared_error)


# Читаем исходные замеры
measurements = read_csv(MEASUREMENTS_FILE)

# Читаем таблицу с ускорением и эффективностью
summaries = read_csv(SUMMARY_FILE)

# Проверяем размеры матриц
sizes = sorted({int(row["size"]) for row in measurements})

for size in sizes:
    # Последовательное время
    seq_rows = [
        row for row in measurements
        if int(row["size"]) == size and row["mode"] == "seq"
    ]

    if len(seq_rows) != 1:
        raise ValueError(
            f"Для размера {size} ожидалась одна "
            "строка последовательного измерения"
        )

    seq_time = to_float(seq_rows[0]["time_seconds"], "time_seconds", seq_rows[0])
    if seq_time <= 0.0:
        raise ValueError(f"Для размера {size} последовательное время не положительно")

    # Параллельные измерения
    parallel = {
        int(row["procs"]): to_float(row["time_seconds"], "time_seconds", row)
        for row in measurements
        if int(row["size"]) == size and row["mode"] == "par"
    }

    summary_rows = [
        row for row in summaries
        if int(row["size"]) == size
    ]

    if len(summary_rows) != 1:
        raise ValueError(
            f"Для размера {size} ожидалась одна "
            "строка в summary.csv"
        )

    summary = summary_rows[0]

    # Оценка доли параллельной части методом наименьших квадратов.
    # В подгонку включаются только значения p, не превышающие число
    # производительных ядер: при переподписке на медленные ядра
    # закон Амдала не описывает поведение и исказил бы оценку P.
    zero = [p for p, time in parallel.items() if time <= 0.0]
    if zero:
        raise ValueError(
            f"Для размера {size} параллельное время не положительно "
            f"при процессах {sorted(zero)}"
        )

    measured_points = [
        (procs, seq_time / par_time)
        for procs, par_time in parallel.items()
        if procs <= PHYSICAL_CORES
    ]

    if not measured_points:
        raise ValueError(
            f"Для размера {size} нет параллельных измерений при "
            f"p <= {PHYSICAL_CORES}, оценить P невозможно"
        )

    p_fraction = estimate_parallel_fraction(measured_points)

    output_file = RESULTS_DIR / f"plot_{size}.csv"

    with output_file.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "procs",
            "seq_time",
            "par_time",
            "speedup",
            "efficiency",
            "amdahl"
        ])

        for procs, par_time in sorted(parallel.items()):
            # Берём ускорение и эффективность из summary.csv
            speedup = to_float(
                summary[f"speedup_{procs}"], f"speedup_{procs}", summary
            )
            efficiency = to_float(
                summary[f"efficiency_{procs}"], f"efficiency_{procs}", summary
            )

            writer.writerow([
                procs,
                seq_time,
                par_time,
                speedup,
                efficiency,
                amdahl_speedup(procs, p_fraction)
            ])

    print(f"Создан {output_file.name} (P={p_fraction:.4f})")

print("Подготовка данных для графиков завершена.")
