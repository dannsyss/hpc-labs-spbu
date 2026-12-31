// Лабораторная работа №2.
// Программа из ЛР1 (R = B^3 + C^2 * E + B * D), распараллеленная с помощью OpenMPI.
//
// Изменения по сравнению с ЛР1 минимальны:
//   * в matmul_par вместо #pragma omp parallel for цикл выполняется
//     только для блока строк текущего процесса
//     [row_begin, row_begin + row_count), после чего MPI_Allgatherv
//     собирает блоки всех процессов в полную матрицу;
//   * поэлементное сложение (sum_all_seq) не распараллеливается:
//     его сложность O(n^2) на порядок меньше сложности умножения,
//     поэтому после каждого умножения оно выполняется целиком
//     на каждом процессе;
//   * в init_matrix строки хранятся в одном непрерывном блоке памяти,
//     чтобы блок строк можно было передать одной операцией OpenMPI;
//   * в main добавлены MPI_Init/MPI_Finalize, разбиение строк между
//     процессами и рассылка входных матриц (MPI_Bcast).
// Остальные функции программы из ЛР1 не изменялись.
//
// Режимы запуска:
//   mpirun -np 1 ./labA_07_mpi seq   <n>  -- последовательная версия
//   mpirun -np <p> ./labA_07_mpi par <n>  -- параллельная OpenMPI-версия
//   mpirun -np <p> ./labA_07_mpi check <n> -- сравнение par с seq

#include <mpi.h>

#include <algorithm>
#include <chrono> // Библиотека для замера времени выполнения
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string>

// ---------------------------------------------------------------------------
// Параметры декомпозиции (заполняются один раз в main)
// ---------------------------------------------------------------------------

int mpi_rank = 0;      // номер текущего процесса
int mpi_size = 1;      // общее число процессов
int row_begin = 0;     // первая строка блока текущего процесса
int row_count = 0;     // число строк в блоке текущего процесса
int *row_counts = nullptr; // число элементов в блоке каждого процесса
int *row_displs = nullptr; // смещение блока каждого процесса

// Разбиение n строк на mpi_size непрерывных блоков. Размеры блоков
// отличаются не более чем на одну строку; работает и при n % size != 0,
// и при size > n (тогда часть процессов получает пустой блок).
void init_row_split(int n)
{
    const int base = n / mpi_size;
    const int rem = n % mpi_size;

    row_count = base + (mpi_rank < rem ? 1 : 0);
    row_begin = mpi_rank * base + std::min(mpi_rank, rem);

    row_counts = new int[mpi_size];
    row_displs = new int[mpi_size];

    for (int r = 0; r < mpi_size; ++r)
    {
        const int count = base + (r < rem ? 1 : 0);
        const int begin = r * base + std::min(r, rem);

        row_counts[r] = count * n; // counts и displs задаются в элементах матрицы
        row_displs[r] = begin * n;
    }
}

// ---------------------------------------------------------------------------
// Работа с матрицами (заменена только функция выделения памяти)
// ---------------------------------------------------------------------------

double **init_matrix(int n)
{
    double **matrix = new double *[n];
    double *data = new double[static_cast<std::size_t>(n) * n](); // одна непрерывная область, зануленная при создании

    for (int i = 0; i < n; i++)
    {
        matrix[i] = data + static_cast<std::size_t>(i) * n; // строка i указывает внутрь этой области
    }

    return matrix;
}

void free_matrix(double **m, int n)
{
    (void)n; // размер больше не нужен: все строки удаляются одним delete[]

    if (!m) return;

    delete[] m[0]; // сначала освобождаем непрерывную область со строками
    delete[] m;    // затем массив указателей
}

double **ones(int n)
{
    double **ones = init_matrix(n);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            ones[i][j] = 1;
        }
    }

    return ones;
}

void set_values(double **a, double fMin, double fMax, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double f = (double)rand() / RAND_MAX;
            a[i][j] = fMin + f * (fMax - fMin);
        }
    }
}

// ---------------------------------------------------------------------------
// Умножение матриц
// ---------------------------------------------------------------------------

// Параллельное умножение: каждый процесс считает свой блок строк,
// затем блоки собираются в полную матрицу на всех процессах.
double **matmul_par(double **a, double **b, int n)
{
    double **res = init_matrix(n);

    // Было: #pragma omp parallel for schedule(static)
    for (int i = row_begin; i < row_begin + row_count; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                res[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    // Собираем блоки строк всех процессов: после этого у каждого
    // процесса находится полная матрица res. Свой блок уже лежит
    // на нужном месте в res, поэтому отправлять его не нужно (MPI_IN_PLACE).
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE,
                   &res[0][0], row_counts, row_displs, MPI_DOUBLE,
                   MPI_COMM_WORLD);

    return res;
}

double **matmul_seq(double **a, double **b, int n)
{
    double **res = init_matrix(n);

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
            {
                res[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    return res;
}

double **matcube_par(double **a, int n)
{
    double **sqr = matmul_par(a, a, n); // Выделили память под промежуточную матрицу, использовали и забыли

    double **res = matmul_par(a, sqr, n);

    free_matrix(sqr, n); // Освобождение памяти промежуточной матрицы

    return res;
}

double **matcube_seq(double **a, int n)
{
    double **sqr = matmul_seq(a, a, n);

    double **res = matmul_seq(a, sqr, n);

    free_matrix(sqr, n);

    return res;
}

double **matsquare_and_mul_par(double **a, double **b, int n)
{
    double **sqr = matmul_par(a, a, n);

    double **res = matmul_par(sqr, b, n);

    free_matrix(sqr, n);

    return res;
}

double **matsquare_and_mul_seq(double **a, double **b, int n)
{
    double **sqr = matmul_seq(a, a, n);

    double **res = matmul_seq(sqr, b, n);

    free_matrix(sqr, n);

    return res;
}

double **sum_all_seq(double **a, double **b, double **c, int n)
{
    double **result = init_matrix(n);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            result[i][j] = a[i][j] + b[i][j] + c[i][j];
        }
    }

    return result;
}

void printm(double **m, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            std::printf("%.3f ", m[i][j]);
        }
        std::printf("\n");
    }
}

// Сравнение матриц с учетом погрешности
bool compare_matrices(double **a, double **b, int n)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            if (std::fabs(a[i][j] - b[i][j]) > 1e-6) // Используем fabs для сравнения с плавающей точкой
            {
                return false;
            }
        }
    }

    return true;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    if (argc != 3)
    {
        if (mpi_rank == 0)
        {
            std::cerr << "Использование: mpirun -np <p> ./labA_07_mpi <seq|par|check> <размер матрицы>\n";
        }
        MPI_Finalize();
        return 1;
    }

    std::string mode = argv[1];
    int n;

    try
    {
        std::size_t pos = 0;
        n = std::stoi(argv[2], &pos);

        if (pos != std::string(argv[2]).size())
        {
            throw std::invalid_argument("Invalid matrix size");
        }
    }
    catch (const std::exception &)
    {
        if (mpi_rank == 0)
        {
            std::cerr << "Размер матрицы должен быть целым числом.\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (mode != "seq" && mode != "par" && mode != "check")
    {
        if (mpi_rank == 0)
        {
            std::cout << "Неизвестный режим. Используйте 'seq', 'par' или 'check'.\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (n <= 0)
    {
        if (mpi_rank == 0)
        {
            std::cerr << "Размер матрицы должен быть положительным\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (mode == "seq" && mpi_size != 1)
    {
        if (mpi_rank == 0)
        {
            std::cerr << "Режим seq следует запускать на одном процессе (mpirun -np 1).\n";
        }
        MPI_Finalize();
        return 1;
    }

    // Разбиение строк между процессами (нужно для par и check).
    init_row_split(n);

    bool check_ok = true;

    // Входные данные генерирует только процесс 0, затем они рассылаются
    // остальным, чтобы все процессы работали с одинаковыми матрицами.
    double **B = init_matrix(n);
    double **C = init_matrix(n);
    double **D = init_matrix(n);
    double **E = ones(n);

    if (mpi_rank == 0)
    {
        srand(42); // Фиксируем значение генератора случайных чисел для воспроизводимости

        int fMin = 1;
        int fMax = 10;

        set_values(B, fMin, fMax, n);
        set_values(C, fMin, fMax, n); // Матрица C
        set_values(D, fMin, fMax, n); // Матрица D
    }

    if (mpi_size > 1)
    {
        const int elements = n * n;

        MPI_Bcast(&B[0][0], elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&C[0][0], elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&D[0][0], elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&E[0][0], elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (mode == "seq")
    {
        auto start_seq = std::chrono::steady_clock::now(); // Получаем временную отметку начала вычислений

        double **B3_seq = matcube_seq(B, n);
        double **C2E_seq = matsquare_and_mul_seq(C, E, n);
        double **BD_seq = matmul_seq(B, D, n);

        double **result_seq = sum_all_seq(B3_seq, C2E_seq, BD_seq, n);

        auto end_seq = std::chrono::steady_clock::now(); // Получаем временную отметку конца вычислений

        std::chrono::duration<double> duration_seq = end_seq - start_seq; // Вычисляем разницу

        std::cout << "Время выполнения последовательного умножения матриц: " << duration_seq.count() << " секунд при размере матриц " << n << " x " << n << "\n";

        std::cout << "TIME_SECONDS=" << duration_seq.count() << "\n";

        free_matrix(result_seq, n);
        free_matrix(BD_seq, n);
        free_matrix(C2E_seq, n);
        free_matrix(B3_seq, n);
    }

    else if (mode == "par")
    {
        MPI_Barrier(MPI_COMM_WORLD); // синхронный старт: замер не включает рассылку данных

        auto start_par = std::chrono::steady_clock::now();

        double **B3_par = matcube_par(B, n);
        double **C2E_par = matsquare_and_mul_par(C, E, n);
        double **BD_par = matmul_par(B, D, n);

        double **result_par = sum_all_seq(B3_par, C2E_par, BD_par, n);

        MPI_Barrier(MPI_COMM_WORLD); // ждём самый медленный процесс

        auto end_par = std::chrono::steady_clock::now();

        std::chrono::duration<double> duration_par = end_par - start_par;

        if (mpi_rank == 0)
        {
            std::cout << "Время выполнения параллельного умножения матриц: " << duration_par.count() << " секунд при размере матриц " << n << " x " << n << ", процессов " << mpi_size << "\n";

            std::cout << "TIME_SECONDS=" << duration_par.count() << "\n";
            std::cout << "PROCS=" << mpi_size << "\n";
        }

        free_matrix(result_par, n);
        free_matrix(BD_par, n);
        free_matrix(C2E_par, n);
        free_matrix(B3_par, n);
    }

    else if (mode == "check")
    {
        double **B3_par = matcube_par(B, n);
        double **C2E_par = matsquare_and_mul_par(C, E, n);
        double **BD_par = matmul_par(B, D, n);

        double **result_par = sum_all_seq(B3_par, C2E_par, BD_par, n);

        // Эталон считает только процесс 0, чтобы не дублировать работу.
        if (mpi_rank == 0)
        {
            double **B3_seq = matcube_seq(B, n);
            double **C2E_seq = matsquare_and_mul_seq(C, E, n);
            double **BD_seq = matmul_seq(B, D, n);

            double **result_seq = sum_all_seq(B3_seq, C2E_seq, BD_seq, n);

            check_ok = compare_matrices(result_seq, result_par, n);

            if (check_ok)
            {
                std::cout << "Результаты совпадают.\n";
            }
            else
            {
                std::cout << "Результаты не совпадают!\n";
            }

            free_matrix(result_seq, n);
            free_matrix(BD_seq, n);
            free_matrix(C2E_seq, n);
            free_matrix(B3_seq, n);
        }

        free_matrix(result_par, n);
        free_matrix(BD_par, n);
        free_matrix(C2E_par, n);
        free_matrix(B3_par, n);
    }

    // Освобождаем все, что живет до конца main
    free_matrix(E, n);
    free_matrix(D, n);
    free_matrix(C, n);
    free_matrix(B, n);

    delete[] row_displs;
    delete[] row_counts;

    // Код возврата должен быть одинаковым на всех процессах.
    int local_code = (mode == "check" && !check_ok) ? 1 : 0;
    int exit_code = 0;
    MPI_Allreduce(&local_code, &exit_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    MPI_Finalize();

    return exit_code; // Возвращаем 1, если режим проверки и результаты не совпадают
}
