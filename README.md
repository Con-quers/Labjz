# Labjz · CSR 稀疏矩阵向量乘法

V2.0 对照串行、OpenMP 行调度、AVX2 和压缩列索引，并将非零元分区与 AVX2 合用。完整实验在同一台机器上测量 16 种矩阵、94 个配置和两项 Roofline 参考值，比较不同稀疏度和行长分布下的耗时、有效带宽与吞吐量。

历史版本包括 [V1.0 串行基线](https://github.com/Con-quers/Labjz/tree/2cdf81d498cbbcf08073514ac86d0f5b6d898449)、[V1.1 OpenMP 线程数对照](https://github.com/Con-quers/Labjz/tree/3dca90746a9959ddb149e290a569bea4ca95fecb)、[V1.2 行长分布与负载均衡](https://github.com/Con-quers/Labjz/tree/d91dabdeec6b824cda7a5ab7f9b51ff97b47e745) 和 [V1.3 AVX2 与列号压缩](https://github.com/Con-quers/Labjz/tree/8a6a85bc3c160f1f388aabf59e61492b9f7d29a1)。

本项目基于 [eliazonta/SpMV 的 97094d8 版本](https://github.com/eliazonta/SpMV/tree/97094d80f0956ac43f2232784e06a6e225a503af)，沿用 [MIT 许可证](LICENSE.md)。[原始串行核](src/sequential.c)保持不变。新增的 [C11 测量入口](src/benchmark.c) 使用固定输入向量，单独计量乘法循环。原版 `src/main.c` 会在迭代间回填向量，计时范围也包括复制和清零。两种入口的耗时不能直接比较。

## 复现实验

需要带 OpenMP 运行库的 GCC、CMake 3.16 或更高版本、Ninja 和 Python 3.9 或更高版本。构建和测量只使用 Python 标准库。以下命令在核心仓库根目录执行。

### V2.0 · 综合对照与 Roofline

完整实验使用支持 AVX2 的 x86 CPU 和 8 个工作线程。最大矩阵有 67,108,864 个非零元，仅 FP32 数值和 32 位列号就需要 512 MiB。请预留足够内存。绘图需要 Matplotlib。以下命令生成新结果，默认不限制逻辑处理器编号。

```powershell
python scripts/run_final.py --output build/final20
python scripts/verify_final.py build/final20
python scripts/plot_final.py build/final20
```

[采集脚本](scripts/run_final.py) 构建 Release、运行 CTest，随后按正序、逆序和轮换顺序测三轮。每轮先测两项参考值，再为各个配置独立启动进程，使用同样的输入生成规则。采集后自动[复核数据](scripts/verify_final.py)。如果两个仓库并列放置，可直接核对[资料仓库](https://github.com/Con-quers/Labjz-materials)内保存的结果。

```powershell
python scripts/verify_final.py ../Labjz-materials/results/v2.0
```

本机正式实验使用以下命令。串行用逻辑处理器 2，所有 8 线程实验及两项参考测试用相同的八个逻辑处理器集合。换机后按实际拓扑调整或省略 `--cpu-order`。

```powershell
python scripts/run_final.py --cpu-order 2 4 6 8 10 12 14 0 --output build/final20-pinned
```

| 输入 | 测量配置 |
| --- | --- |
| 均匀行长，N 取 4,096、65,536、262,144、1,048,576，K 取 4、16、64 | 原始串行、静态、动态（块大小 128 行）、按非零元分区、静态 AVX2 32 位，列数允许时再测静态 AVX2 16 位 |
| 长行集中和整行打散，N 取 65,536、262,144，平均 K 为 16 | 上述配置再加 `nnz_avx2_32`，列数允许时同时测 `nnz_avx2_16` |

新组合使用 `--schedule nnz --variant avx2_32` 或 `--schedule nnz --variant avx2_16`。先在 CSR 行指针中选取连续行边界，再由每个线程对自己的行执行八路 FP32 乘法和归约。分区、压缩在预热前完成，按进程记录一次。每个线程按行独占写回，避免拆分长行和跨线程归约。若同一行特别长，负载仍可能不均衡。

### V1.3 · AVX2 与列索引压缩

完整实验需要支持 AVX2 的 x86 处理器。第一条命令构建 Release、运行 CTest 并采集数据。第二条命令[从原始批次复算统计量](scripts/verify_simd.py)，无需重新计时。第三条命令用 Matplotlib 绘制 1 线程和 8 线程对照图。

```powershell
python scripts/run_simd.py --output build/simd13
python scripts/verify_simd.py build/simd13
python scripts/plot_simd.py build/simd13/summary.csv build/simd13/simd.png
```

默认由系统调度线程。本机正式采集使用以下命令，串行和单线程都使用逻辑处理器 2，8 线程使用下列八个编号的集合。换机时请先核对处理器编号，或省略 `--cpu-order`。可用 `--threads 1` 只测单线程，默认绘图脚本需要两档完整数据。

```powershell
python scripts/run_simd.py --cpu-order 2 4 6 8 10 12 14 0 --output build/simd13-pinned
```

[测量脚本](scripts/run_simd.py) 复用 V1.0 的九种均匀输入，在同一轮重新测量原始串行核。每档线程数都用 `schedule(static)`。下表的位数仅指列号，行指针始终为 32 位，数值与输入、输出向量始终为 FP32。

| `--variant` | 行内计算 | 列号 | 适用范围 |
| --- | --- | --- | --- |
| `scalar32` | V1.1 的标量核 | 32 位 | 同线程数对照 |
| `avx2_32` | AVX2 加标量尾部 | 32 位 | CPU 支持 AVX2 |
| `scalar16` | 标量 | 16 位无符号 | 列数 ≤ 65,536 |
| `avx2_16` | AVX2 加标量尾部 | 16 位无符号 | CPU 支持 AVX2 且列数 ≤ 65,536 |

### V1.2 · 固定线程数比较调度策略

```powershell
python scripts/run_balance.py --output build/balance12
python scripts/plot_balance.py build/balance12/summary.csv build/balance12/balance.png --threads 8
```

[测量脚本](scripts/run_balance.py) 先构建 Release 并执行 CTest。默认测量 12 种输入，每种都运行串行对照和 4、8 线程下的三种策略，共 84 个配置。可用 `--threads 4` 缩小范围，`--chunk 128` 指定动态调度的行块大小。[绘图脚本](scripts/plot_balance.py) 需要 Matplotlib，线程数须在测量结果中存在，图中 1 倍对应同一输入、同一线程数的静态调度。

默认由系统分配处理器。本机正式采集使用下面的命令，处理器顺序沿用 V1.1 的前八个编号。换机时可省略 `--cpu-order` 或根据本机拓扑调整。重复运行请换一个空目录。

```powershell
python scripts/run_balance.py --cpu-order 2 4 6 8 10 12 14 0 --output build/balance12-pinned
```

### V1.1 · 串行与 OpenMP 线程数对照

```powershell
python scripts/run_openmp.py
```

默认由操作系统选择可用处理器，运行 9 种输入、每种 7 个配置。脚本会先构建 Release 并运行测试。若可用逻辑处理器少于 32 个，可以用 `--threads 1 2 4 8` 选择较小的线程数组合，串行对照始终保留。

本机正式实验指定了逻辑处理器顺序。以下编号适用于本次测量的 i9-13980HX，换机时需重新核对拓扑。

```powershell
python scripts/run_openmp.py --cpu-order 2 4 6 8 10 12 14 0 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 1 3 5 7 9 11 13 15
```

`--cpu-order` 给出允许使用的逻辑处理器编号。串行与 OpenMP 单线程都使用第一个编号，p 线程使用前 p 个编号组成的集合。该设置仅限制测量进程的可用 CPU 范围，具体线程在集合内由系统调度。

### 仅测原始串行核

```powershell
python scripts/run_baseline.py --cpu 2
```

这条命令单独测量九组串行输入。编号从 0 开始，`--cpu 2` 将测量进程限制在第 3 个逻辑处理器。若该编号不可用，换成允许使用的编号或省略此参数。

### 输出与绘图

每次运行将数据保存在 `build/runs/<时间戳>/`。可用 `--output <目录>` 指定新目录或空目录，已有结果不会被覆盖。

| 文件 | 用途 |
| --- | --- |
| `environment.json` | CPU、系统、编译器、编译参数、计时器、逻辑处理器编号和源文件校验值 |
| `samples.csv` | 每批原始毫秒数。对照实验还记录轮次 round 和轮内位置 position |
| `summary.csv` | 每种配置的单次耗时中位数、MAD、吞吐量和校验结果。对照实验另列相应加速比 |
| `runs.csv` | 仅 V1.3 生成。每个进程一行，记录轮次、顺序和预热前的列号压缩耗时 |
| `ceiling_samples.csv`、`ceilings.csv` | 仅 V2.0 生成。两项参考测试的 54 条原始记录、速率中位数和 MAD |
| `workloads.csv` | 仅调度实验生成。记录每个进程计时后的各线程非零元数、最大值与均值之比及分区耗时 |

可选的 [绘图脚本](scripts/plot_openmp.py) 依赖 Matplotlib，读取完整六档线程数的汇总表。下例使用新的输出目录，重复运行请换目录名。

```powershell
python scripts/run_openmp.py --output build/example
python scripts/plot_openmp.py build/example/summary.csv build/example/speedup.png
```

实际测量数据保存在[资料仓库](https://github.com/Con-quers/Labjz-materials)。`build/` 下的编译产物和临时运行记录由 Git 忽略。

## 单独构建、测试或运行

```powershell
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.\build\release\spmv_bench.exe --has-avx2
.\build\release\spmv_bench.exe --threads 8 --size 65536 --per-row 16 --pattern clustered --schedule nnz --variant avx2_16
.\build\release\roof_bench.exe --mode triad --threads 8 --csv
.\build\release\roof_bench.exe --mode compute --threads 8 --csv
.\build\release\spmv_bench.exe --size 65536 --per-row 64 --threads 8 --variant scalar32
.\build\release\spmv_bench.exe --size 65536 --per-row 64 --threads 8 --variant avx2_16
.\build\release\spmv_bench.exe --size 65536 --per-row 16 --seed 2026 --warmup 5 --samples 9 --repeat 32
.\build\release\spmv_bench.exe --size 65536 --per-row 16 --seed 2026 --warmup 5 --samples 9 --repeat 32 --threads 8
.\build\release\spmv_bench.exe --size 65536 --per-row 16 --pattern clustered --threads 8 --schedule dynamic --chunk 128
.\build\release\spmv_bench.exe --size 65536 --per-row 16 --pattern clustered --threads 8 --schedule nnz
.\build\release\spmv_bench.exe --matrix data/arc130.mtx --repeat 1000
```

在 Linux 下可用 `./build/release/spmv_bench`。CMake 3.16 至 3.19 可在构建目录内运行 `ctest --output-on-failure`。用 `--help` 查看参数，用 `--csv` 输出每批数据。单独运行可执行文件时，CPU 分配由操作系统决定。

## 并行实现与正确性

省略 `--threads` 时运行原始串行核。指定 `--threads P` 时启用 OpenMP，P 取 1 至 256。单线程 OpenMP 同样进入并行区。`--schedule` 仅用于 OpenMP，默认选择 `static`。

| 策略 | 工作如何分给线程 |
| --- | --- |
| `static` | 直接调用 [V1.1 的 OpenMP 核](src/spmv_omp.c)，用 `schedule(static)` 分配外层行循环 |
| `dynamic` | 空闲线程继续领取行块，默认每块 128 行。只有该模式接受 `--chunk` |
| `nnz` | 在 CSR 行指针中二分查找最接近 `t × nnz / P` 的行边界，线程 t 处理相邻两个边界之间的行 |

[分区算法](src/spmv_balance.c) 使用 64 位整数比较距离。构建边界需要 `O(P log N)` 时间和 `O(P)` 空间。行指针和线程数不变时可重复使用。全空矩阵按行均分，极长的单行可能使部分线程没有任务。使用标量核时，三种调度策略都保留串行的行内求和顺序。每行仅由一个线程覆盖写入 `y[i]`，函数返回前所有线程完成同步。

程序关闭动态调整线程数，每次检查实际参与的线程数。若运行库限制导致人数不足，程序返回错误并停止采集。标量并行输出必须逐行等于原始 FP32 串行结果。所有配置都要通过逐行 FP64 校验。

[并行测试](test/test_openmp.c) 覆盖非方阵、空行、不等长行、行数小于线程数、行数不能整除线程数以及重复覆盖输出。CTest 还检查了单线程 OpenMP、上游样例、非法参数与受限线程数。

[负载均衡测试](test/test_balance.c) 还用穷举参照检查分区边界，覆盖全空矩阵、单个极长行、大整数前缀和及各线程计数，并逐行核对三种策略的输出。

### 向量指令与列索引

[向量核](src/spmv_simd.c) 使用函数级 `target("avx2")`，在运行时检查 CPU 能力。没有对整个程序启用 AVX2 或快速浮点重排。`--has-avx2` 输出 `yes` 或 `no`。若不支持，标量模式仍可用，显式请求 AVX2 时返回错误。`--variant` 必须配合 `--threads`，默认静态调度，AVX2 也可用 `--schedule nnz`。省略 `--variant` 可运行原有调度实验。

内层每次从 CSR 连续读取 8 个系数和列号。16 位模式先把列号零扩展到 32 位，再用 `_mm256_i32gather_ps` 读取 x。长行采用两组独立累加器，最后横向求和。行尾不足 8 个元素时逐个累加，空行写零。`vector_nnz` 为各行完整八元组包含的元素总数。每行只有 4 个非零元时该值为零。

AVX2 改变加法结合顺序，因此单独记录与串行 FP32 的最大绝对差 `max_serial_diff`，每行差异上限为下述 FP64 误差限的两倍。同一计算顺序在不同线程数与索引宽度下须有相同校验值。[单元测试](test/test_simd.c) 覆盖行长 0 至 71、非对齐读取、重复写入、合法列号 65,535 和超范围输入。

## 输入和测试

- 合成输入由 [csr_input.c](src/csr_input.c) 在内存生成。每行通过部分 Fisher–Yates 洗牌无放回抽取列号并排序，数值为带符号的 1 至 1024 的整数除以 1024。伪随机数序列使用固定宽度的整数运算，种子可以为 0。
- `--per-row K` 表示平均行长。默认 `--pattern uniform` 每行恰有 K 个非零元，沿用 V1.0 的输入序列。`clustered` 的前 1/8 行各有 25K/4 个非零元，其余行各有 K/4 个。`shuffled` 将同一种子生成的集中矩阵整行打乱，保持行内列号与数值不变。打乱会改变输出向量的行序，校验值只在同一模式内比较。
- 两种非均匀输入要求 N 为 8 的倍数、K 为 4 的倍数且 25K/4 不超过列数。三种输入均有 `N × K` 个非零元。
- 文件输入沿用上游两份样例的文本格式。首行是行数、列数和存储条目数，之后每行是从 1 开始的行号、列号及数值。支持乱序坐标、非方阵和空行，保留显式零及重复坐标。此处的 `nnz` 按存储条目计。带有 `%%MatrixMarket` 横幅的通用格式不在本版支持范围内。
- `--matrix` 与 `--size`、`--per-row`、`--seed`、`--pattern` 互斥。每维最多 16,777,216，存储条目最多 67,108,864。实际可处理规模还取决于可用内存。
- [串行核测试](test/test_kernel.c) 包括手算例与 252 组独立稠密乘法对照。[输入测试](test/test_input.c) 检查种子复现、列号唯一性、空行、边界和格式错误。CTest 另跑两个上游文件、合成输入和非法参数用例。

## 测量口径

| 参数 | 对照实验设置 |
| --- | --- |
| 方阵阶数 N | V1.1 和 V1.3 取 4,096、65,536、262,144。V1.2 取后两种。V2.0 另加 1,048,576 |
| 平均行长 K | V1.1 和 V1.3 取 4、16、64，仅测固定行长。V1.2 取 16 和 64，各测三种行长分布。V2.0 测三档均匀输入和两档规模的 K=16 非均匀输入 |
| 输入 | 种子 2026，`nnz = N × K`，稀疏度为 `1 − K / N` |
| 数据类型 | 数值与向量使用 FP32，行指针为 32 位整数。列索引默认 32 位，压缩后为 16 位无符号整数 |
| 计时 | Windows 使用 QueryPerformanceCounter，Linux 使用 CLOCK_MONOTONIC |
| 采样 | 每轮每配置先预热 5 次，再采样 9 批。每批调用 `max(1, floor(2^25 / nnz))` 次 |

V1.3 为四轮，每个配置共 36 批。四种计算方式在同一档线程数下各占每个位置一次，宽矩阵的两种方式各先运行两次。V1.1 和 V1.2 为三轮，每个配置共 27 批。单独运行串行脚本时保留 V1.0 的一轮 9 批。每轮每配置独立启动进程，固定种子重新生成相同输入。

计时包括连续乘法调用和循环开销。OpenMP 还计入每次进入并行区、核对线程数、同步和离开并行区的开销。读取、生成、分配、校验和文件输出都在计时区间外。所有轮次使用相同的非恒定向量 x，直接覆盖 y。

1. 单批的平均单次耗时为 `elapsed_ms / repeat`。对全部批次取中位数得到 `median_ms`。
2. `mad_ms` 为各批单次耗时与中位数之差的绝对值的中位数。保留所有批次。
3. 每条存储记录按一次乘法和一次加法计，`GFLOP/s = 2 × nnz / (median_ms × 10^6)`。
4. `speedup_vs_serial` 为同一输入的串行中位耗时除以本配置中位耗时，V1.1 脚本中名为 `speedup`。并行效率为该加速比除以线程数。V1.2 另列 `speedup_vs_static`，分子换成同一输入、同一线程数的静态调度中位耗时，串行配置的这一列留空。
5. 每轮每配置采样后，使用双精度累加得到各行参考值。允许误差为 `1e-6 + 1e-5 × Σ|aᵢⱼ xⱼ|`。非有限结果或任一行超差会使程序失败。原始表中的 `max_abs_error` 和 `checksum` 为该进程最终输出的校验信息，同一进程的九批共享这两个值。

### V2.0 · 模型和读表方法

每个 SpMV 配置 3 轮共 27 批。`samples.csv` 的 `pack_ms`、`partition_us`、校验值和误差由同一进程的 9 批共享。`summary.csv` 中的准备成本各取三轮中位数，`speedup_vs_serial` 和 `speedup_vs_static` 均使用本次相同输入的对照。`static` 指 8 线程 32 位标量核。串行配置不计算相对静态加速比或 8 线程 Roofline 比值。

1. [测量参考值](src/roof_bench.c)时每轮预热 3 次，采 9 次，计时外逐项验证。`triad` 在三个 FP32 数组上计算 `a = b + 1.5 × c`，每个数组含 2²⁵ 个元素，总计 384 MiB。每个元素计两读一写，共 12 字节。`compute` 每线程使用 12 组独立的八路向量，迭代 2²³ 次，每轮分开做乘法和加法。两者分别取 27 个速率的中位数 B 和 P。
2. 每次 SpMV 计 `F = 2 × nnz` 次浮点运算。模型假设 CSR 数组、x 和 y 各传输一次，`Q = (4 + 列号字节数) × nnz + 4 × (3N + 1)`。`intensity = F / Q`，`bandwidth_gbs = Q / (median_ms × 10⁶)`。这里的 Q 比 V1.3 的 `csr_bytes` 多计了两个向量。
3. 8 线程经验参考值 `roof_gflops = min(P, B × intensity)`，`roof_ratio` 为实测 GFLOP/s 除以该参考值。模型没有统计缓存行重复读取、写分配或跨次缓存复用。小矩阵可能超过以大数组测出的参考线，不对比值截顶。原始 Roofline 模型使用 DRAM 流量，详见 [Williams 等人的论文，第 3 节](https://people.eecs.berkeley.edu/~kubitron/courses/cs252-S09/handouts/papers/RooflineVyNoYellow.pdf)。

### V1.3 · 吞吐量和转换成本

- `speedup_vs_scalar32` 将相同线程数的标量 32 位中位耗时除以当前中位耗时。`speedup_vs_serial` 使用原始串行核作分子。压缩模式另有 `speedup_vs_same_kernel32`，固定计算方法只比较索引宽度。
- `csr_bytes = 4 × (N + 1) + (4 + 列号字节数) × nnz`，包含行指针、列号和数值。`csr_gbps = csr_bytes / (median_ms × 10⁶)`，单位 GB/s。该量描述每秒处理的逻辑 CSR 字节，不含 x、y、验证用备份及实际缓存行传输，不能解读为硬件内存带宽。
- 每个压缩配置在预热前分配一次缓冲区，检查列号范围并转换。`pack_ms` 取四轮耗时的中位数。计时乘法复用压缩索引。原始列号保留给验证程序，因此进程峰值内存会增加。
- 若压缩后每次节省 `Δt` 毫秒，`packing_break_even_calls = ceil(pack_ms / Δt)` 估算需要复用多少次才能抵消转换开销，最少为 1。对照是同线程、同计算方式的 32 位版本。无正收益或未压缩时该列留空。

### V1.2 · 分区成本与负载

每个 `nnz` 进程在预热前构建 1,024 次分区，记录平均微秒数，计时循环复用最后一次的边界。汇总表的 `partition_us` 为三轮记录的中位数。`estimated_first_ms = median_ms + partition_us / 1000` 只估计稳态单次乘法加一次分区的时间，未测冷启动。

计时结束后，OpenMP 进程额外执行一次乘法，记录各线程处理的非零元数 `worker_nnz`，串行进程直接记录总数。`max_to_mean` 是最多的线程工作量除以线程平均工作量，越接近 1 表示非零元数越均衡。汇总表取三轮的中位数。动态分配每次可能不同，这三次观察无法还原计时批次中每个线程的实际任务。

上游的 [Makefile](Makefile)、[原版命令说明](https://github.com/eliazonta/SpMV/blob/97094d80f0956ac43f2232784e06a6e225a503af/README.md) 和 CUDA 源码保留供对照。课程实验使用上面的 CMake 入口，在 CPU 上独立运行。
