# Labjz · CSR 稀疏矩阵向量乘法

V1.0 为单线程 CPU 建立基线。程序计算 `y = Ax`，用双精度参考值检查每一行，再报告单次乘法耗时和吞吐量。正式实验比较三个方阵规模和三种每行非零元数量。

本项目基于 [eliazonta/SpMV 的 97094d8 版本](https://github.com/eliazonta/SpMV/tree/97094d80f0956ac43f2232784e06a6e225a503af)，沿用 [MIT 许可证](LICENSE.md)。[原始串行核](src/sequential.c)保持不变。新增的 [C11 测量入口](src/benchmark.c) 使用固定输入向量，单独计量乘法循环。原版 `src/main.c` 会在迭代间回填向量，计时范围也包括复制和清零。两种入口的耗时不能直接比较。

## 复现实验

使用 GCC、CMake 3.16 或更高版本、Ninja 和 Python 3.9 或更高版本。Python 脚本只依赖标准库。以下命令在核心仓库根目录执行。

```powershell
python scripts/run_baseline.py --cpu 2
```

这条命令依次完成 Release 构建、CTest、九组测量和结果导出。编号从 0 开始，`--cpu 2` 将测量进程限制在第 3 个逻辑处理器。若该编号不可用，换成允许使用的编号或省略此参数。省略时由系统调度。比较不同实现时请保持硬件、编译参数、数据、计时方法和线程放置策略一致。

每次运行将数据保存在 `build/runs/<时间戳>/`。可用 `--output <目录>` 指定新目录或空目录，已有结果不会被覆盖。

| 文件 | 用途 |
| --- | --- |
| `environment.json` | CPU、系统、编译器、编译参数、计时器、逻辑处理器编号和源文件校验值 |
| `samples.csv` | 每批测量的原始耗时，单位为毫秒 |
| `summary.csv` | 每种输入的单次耗时中位数、离散程度、吞吐量和数值校验结果 |

实际测量数据保存在[资料仓库](https://github.com/Con-quers/Labjz-materials)。`build/` 下的编译产物和临时运行记录由 Git 忽略。

## 单独构建、测试或运行

```powershell
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.\build\release\spmv_bench.exe --size 65536 --per-row 16 --seed 2026 --warmup 5 --samples 9 --repeat 32
.\build\release\spmv_bench.exe --matrix data/arc130.mtx --repeat 1000
```

在 Linux 下可用 `./build/release/spmv_bench`。CMake 3.16 至 3.19 可在构建目录内运行 `ctest --output-on-failure`。用 `--help` 查看参数，用 `--csv` 输出每批数据。单独运行可执行文件时，CPU 分配由操作系统决定。

## 输入和测试

- 合成输入由 [csr_input.c](src/csr_input.c) 在内存生成。每行通过部分 Fisher–Yates 洗牌无放回抽取 K 个列号并排序，数值为带符号的 1 至 1024 的整数除以 1024。伪随机数序列使用固定宽度的整数运算，种子可以为 0。每一行都恰有 K 个非零元。
- 文件输入沿用上游两份样例的文本格式。首行是行数、列数和存储条目数，之后每行是从 1 开始的行号、列号及数值。支持乱序坐标、非方阵和空行，保留显式零及重复坐标。此处的 `nnz` 按存储条目计。带有 `%%MatrixMarket` 横幅的通用格式不在本版支持范围内。
- `--matrix` 与 `--size`、`--per-row`、`--seed` 互斥。每维最多 16,777,216，存储条目最多 67,108,864。实际可处理规模还取决于可用内存。
- [串行核测试](test/test_kernel.c) 包括手算例与 252 组独立稠密乘法对照。[输入测试](test/test_input.c) 检查种子复现、列号唯一性、空行、边界和格式错误。CTest 另跑两个上游文件、合成输入和非法参数用例。

## 测量口径

| 参数 | V1.0 设置 |
| --- | --- |
| 方阵阶数 N | 4,096、65,536、262,144 |
| 每行非零元数量 K | 4、16、64 |
| 输入 | 种子 2026，`nnz = N × K`，稀疏度为 `1 − K / N` |
| 数据类型 | 数值与向量使用 FP32，行指针和列索引在本机均为 32 位整数 |
| 计时 | Windows 使用 QueryPerformanceCounter，Linux 使用 CLOCK_MONOTONIC |
| 采样 | 每组先预热 5 次，再采样 9 批。每批调用 `max(1, floor(2^25 / nnz))` 次 |

计时区间仅包含连续的 `spmv_csr` 调用及循环开销。数据读取、生成、内存分配、参考计算和文件输出都在计时区间外。所有轮次使用同一个非恒定向量 x，直接覆盖 y。

1. 单批的平均单次耗时为 `elapsed_ms / repeat`。对九批取中位数得到 `median_ms`。
2. `mad_ms` 为九个单次耗时与中位数之差的绝对值的中位数。保留所有批次。
3. 每条存储记录按一次乘法和一次加法计，`GFLOP/s = 2 × nnz / (median_ms × 10^6)`。
4. 每组完成后，使用双精度累加得到各行参考值。允许误差为 `1e-6 + 1e-5 × Σ|aᵢⱼ xⱼ|`。非有限结果或任一行超差会使程序失败。原始表中的 `max_abs_error` 和 `checksum` 为该矩阵最终输出的校验信息，同一组的各行共享这两个值。

上游的 [Makefile](Makefile)、[原版命令说明](https://github.com/eliazonta/SpMV/blob/97094d80f0956ac43f2232784e06a6e225a503af/README.md) 和 CUDA 源码保留供对照。课程实验使用上面的 CMake 入口，在 CPU 上独立运行。
