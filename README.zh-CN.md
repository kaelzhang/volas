[![ci](https://github.com/kaelzhang/volas/actions/workflows/ci.yml/badge.svg)](https://github.com/kaelzhang/volas/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/kaelzhang/volas/branch/main/graph/badge.svg)](https://codecov.io/gh/kaelzhang/volas)
[![PyPI version](https://img.shields.io/pypi/v/volas.svg)](https://pypi.org/project/volas/)
[![Python versions](https://img.shields.io/pypi/pyversions/volas.svg)](https://pypi.org/project/volas/)

# [![volas](docs/social.png)](https://github.com/kaelzhang/volas)

[English](README.md) | 简体中文

> 面向股票 / K 线（OHLCV）时间序列数据的高性能 Rust 列式内核。

**volas** 是一个 Rust 驱动、pandas 风格的 `DataFrame`，专为实时 OHLCV 流水线打造：内置 [**254** 个交易指标](INDICATORS.md)，支持增量 O(lookback) 刷新，输出可直接交给 NumPy / Torch 使用。

它**不是**通用 pandas 替代品，而是一个窄而快、专服务于 K 线 / OHLCV 工作流的 DataFrame：append 一根新 bar，指标列保持缓存，只刷新受影响的尾部。

**volas** 同时也是一个 Rust [crate](crates/volas/README.zh-CN.md)，其指南涵盖数据模型、受检写入、directive 引擎、通用滚动与 EWM 窗口、内存预算、CSV 读写与时间框架累积。[Rust 指标规则](docs/indicator-inputs.md#rust-indicator-continuations)介绍 directive 校验与延续状态语义；3.x 到 4.x 的变动参见[迁移指南](docs/migration-3-to-4.md#rust-api-and-carried-state)。

<!-- doc-example: setup
bars = DataFrame({name: df[name].to_numpy() for name in df.columns})
bars.to_csv("aapl_1m.csv", index=False)
new_bar = DataFrame({"open": [101.0], "high": [101.6], "low": [100.7], "close": [101.2], "volume": [1500.0]})
-->
```python
from volas import read_csv

df = read_csv("aapl_1m.csv")

# 把指标 directive 作为 DataFrame 列缓存。
df["rsi:14"]
df[["macd", "macd.signal", "atr:14"]]

# 在实时循环中：
df.append(new_bar)     # 一行 OHLCV frame
df["rsi:14"]           # 只刷新受影响的尾部，O(lookback)
df.fulfill()           # 批量读取前，刷新其余已缓存的指标
features = df.to_numpy()
```

- 内置 **254** 个指标，directive 与 TA-Lib 对齐。指令的命令名和子命令名均按 ASCII 忽略大小写。缓存指令的 DataFrame 要求绝对行尾 `origin + height <= 2**53`。参见[指令语法与刷新](docs/directives.md)。ALMA 保留极小高斯权重乘以价格后的贡献，SWMA、T3、ADOSC 和 KDJ 保留可表示的次正规加权值。RSI 和 CMO 在微小涨跌和长时间横盘后保留涨跌比值。PPO 和 BIAS 在均线差溢出时保留可表示的百分比，NVI 和 PVI 在价格骤降后保留增长因子。参见[指标数值规则](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)。
- 比较指令取负后，追加数据时仍保留可空的 `int64` 类型。参见[指令语法与刷新](docs/directives.md)。
- `append` 后增量刷新：**O(lookback)**，不是 O(n)——之前取出的 Series 或 Arrow / DLPack 导出仍被持有时也一样（[快照契约](docs/zh-CN/interop.md#与-arrowdlpack-互操作零拷贝)）
- Rust 内核，运行时无 pandas 依赖
- pandas 风格索引支持 `.loc`、`.iloc`、`.at`、`read_csv` 和 `to_numpy`。即使 CSV 只有表头，缺失的 `index_col` 也会抛出 `KeyError`。选作索引的 CSV 表头为空时，索引保持无名。
- 提供单列值的 NumPy 数组必须是一维。输出可直接交给 NumPy / Torch。

```sh
pip install volas
```

在可复现的 benchmark 套件中，**volas** 在大多数实时更新指标场景下都快于 pandas、polars、stock-pandas 和 TA-Lib。

## 为什么选 volas

- **pandas 风格 API** `.loc` / `.iloc` / `.at`、`read_csv`、`to_numpy` 和重采样都按熟悉的方式使用——面向 OHLCV 工作流，换一个 import 代码基本不动。它**不是**通用 pandas 替代品。（参见[哪些不在覆盖范围内](pandas-differences/indexing-and-assignment.md#index-limitations)）
- **在实时 OHLCV 指标计算上很快**，且 benchmark 可复现——具体结果以持续更新的[实时 benchmark 报告](https://volas.ost.ai)为准。
  - 按当前已发布报告的默认口径，在 **139 / 157** 个覆盖指标上胜过 TA-Lib——可通过 `make benchmark` 复现。
  - 在增量更新（每来一根新 bar）计算中，volas 在**所有**指标上都是**所有**类库中最快的——比 TA-Lib 快 **~5×**，比 pandas 最高快约 **~360×**。
- **为实时 tick 而生。**新 bar 只触碰受影响的尾部（`O(lookback)`，不是 `O(n)`）；指标以微秒级刷新，不做整列重算。
- **Rust 在内，NumPy / Torch 在外。**编译型内核，热路径经过**汇编指令级**的性能优化，运行时零 pandas 依赖；`to_numpy()` 直接喂给 NumPy 和 `torch.Tensor` 流水线。

![volas 如何在 append 后只刷新 stale tail](https://volas.ost.ai/animated_gif/after-append-indicator-zh-cn.gif)

### 我为什么要做 volas

这些年我一直在做量化交易信号系统的研究，而很长一段时间里，`pandas` 只是我为了把活儿干完不得不交的「税」。光是读一个几十万根 K 线的 CSV，算上几个指标、清洗、再做归一化——单单这一道数据处理，往往就要 10 到 20 分钟，真正的研究还没开始就先耗掉了。

回测让情况更糟。为了诚实地模拟实盘，你得把历史数据一根一根地喂进去——通常是更细的周期，比如 1 分钟 K 线——每来一根就 append 到 `DataFrame` 后面，再把所有指标在整张表上从头重算一遍，如此反复，去逼近实盘里真实流入的 OHLCV。这里头大量都是纯粹的浪费——同样的列在每一步被推倒重算——拿几年的 1 分钟数据跑下来，单这一块重复劳动就能把一次回测拖上**好几个小时**。我想试的每一个想法、想扫的每一组参数，都要再交一遍这份税——决定研究节奏的，成了工具，而不是思路。

于是我不再缝缝补补，而是把整个底层数据系统从头重写，彻底抛弃 `pandas`。这一注押对了：当年要 10–20 分钟的那一道数据处理，如今几秒钟就跑完；曾经把回测拖得没完没了的逐根重算，如今几乎可以忽略不计。回测本身仍有实打实的活要干——策略逻辑、撮合成交、账目结算——但数据层已经不再是我枯坐干等的那一环。**volas** 就是这套数据层：在最要紧的地方快了数百倍，终于快到可以让工具彻底退到一边。

### 什么时候该用 volas

volas **不是**通用 pandas 替代品。一般的 DataFrame 分析请继续用 pandas 或 polars。它是一个窄而快的 DataFrame，专门服务于这一类场景：**新的 OHLCV bar 到来后，指标必须立刻刷新**：

| | pandas | polars | TA-Lib | volas |
| --- | :---: | :---: | :---: | :---: |
| pandas 风格索引（`.loc` / `.iloc` / `.at`） | ✅ | ❌ | ❌ | ✅ |
| OHLCV 原生的指标 directive（`df['rsi:14']`） | ❌ | ❌ | ✅ | ✅ |
| 由 frame 自身维护的指标缓存 | ❌ | ❌ | ❌ | ✅ |
| 新 bar 上的增量 `O(lookback)` 刷新 | ❌ | ❌ | ❌ | ✅ |
| Rust 内核、运行时无 pandas | ❌ | ✅ | C | ✅ |
| 导出到 NumPy / Torch | ✅ | ✅ | 数组 | ✅ |

## 目录
- [安装](#安装)
- [快速上手](#快速上手)
- [用法](#用法)
- [有界滚动窗口](#有界滚动窗口)
- [复制与 pickle](#复制与-pickle)
- [累积与 DatetimeIndex](docs/zh-CN/cumulation.md#累积与-datetimeindex)
- [TimeFrame](docs/zh-CN/cumulation.md#timeframe)
- [directive 的语法](#directive-的语法)
- [索引与选择](#索引与选择)
- [写入与赋值](#写入与赋值)
- [时区](#时区)
- [缺失值（`volas.NA`）](#缺失值volasna)
- [与 pandas 互操作](docs/zh-CN/interop.md#与-pandas-互操作)
  - [datetime 列是 UTC 瞬时](docs/zh-CN/interop.md#datetime-列是-utc-瞬时)
- [与 Arrow、DLPack 互操作（零拷贝）](docs/zh-CN/interop.md#与-arrowdlpack-互操作零拷贝)
- [错误处理](#错误处理)
- [内置指标](#内置指标)
- [许可证](#许可证)
- [面向开发者](#面向开发者)

## 安装

```sh
pip install volas
```

从 volas 3 升级请参阅 [volas 4 迁移指南](docs/migration-3-to-4.md)。

支持 CPython 3.11 至 3.15。Linux（x86_64 / aarch64）、macOS（x86_64 / arm64）和 Windows（x86_64）均提供预编译 wheel。如需从源码本地构建，请参见[面向开发者](#面向开发者)。

30 秒内验证安装，然后查看 [`examples/`](examples/)——每个脚本都自包含、运行成功会打印一行 `OK:`：

[![在 Colab 中试用 quickstart](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaelzhang/volas/blob/main/examples/notebooks/volas_quickstart.ipynb)
[![在 GitHub Codespaces 中打开 notebook](https://img.shields.io/badge/Codespaces-Open%20notebook-181717?logo=githubcodespaces&logoColor=white)](https://codespaces.new/kaelzhang/volas)

```sh
pip install volas
python examples/00_install_check.py
python examples/03_live_ohlcv_append.py   # append 一根 bar，只刷新受影响的尾部
```

更多文档：[TA-Lib 迁移](docs/migration-talib.md)、[pandas 迁移](docs/migration-pandas.md)、[directive 速查](docs/directive-cheatsheet.md)、[什么时候不该用 volas](docs/when-not-to-use.md)。

## 快速上手

```py
from volas import DataFrame

df = DataFrame({
    'open':   [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    'high':   [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
    'low':    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    'close':  [3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    'volume': [100, 200, 300, 400, 500, 600],
})

# 普通的一列 -> Series
df['close']
# 0    3.0
# 1    4.0
# 2    5.0
# 3    6.0
# 4    7.0
# 5    8.0
# Name: close, dtype: float64

# 一个指标 directive -> Series（`close` 的 2 周期 SMA）
df['ma:2']
# 0   <NA>
# 1    3.5
# 2    4.5
# 3    5.5
# 4    6.5
# 5    7.5
# Name: ma:2, dtype: float64

# 一个布尔 directive -> bool Series，可直接用作行掩码
bullish = df['close > open']
df[bullish]                      # close > open 的那些行组成的 DataFrame

# 一次性多个 directive -> DataFrame
df[['ma:2', 'ma:3', 'close > open']]

# 导出到 NumPy（以及零拷贝地导出到 Arrow / DLPack——见互操作小节）
df['close'].to_numpy()           # 1 维 ndarray
df.to_numpy()                    # 2 维 ndarray（行 x 列）
```

`np.asarray(df, dtype=...)` 遵循 `df.to_numpy()` 的 dtype 和缺失值规则。NumPy 导出会创建新数组，传入 `copy=False` 会抛出 `ValueError`。同质数值矩阵保留原生 dtype，受支持的混合列导出为 `object`（空帧导出为 `float64`）；显式浮点导出（`float64` / `float32` / `float16`）仅在目标能精确容纳时接受整数或 datetime 值（`±2**53` 对 `float64`、`±2**24` 对 `float32`、`±2**11` 对 `float16` 内的所有整数均精确；在目标有限范围内需超过 53 / 24 / 11 位有效位且目标无法精确表示时抛出 `PrecisionLossError`，即 `ValueError`，例如 `2**60` 可写入 `float64` 而 `2**53 + 1` 报错；整数超出 `float16` 有限范围 `±65504` 或有限浮点超出 `float32` / `float16` 范围则抛出 `OutOfBoundsError`，即 `OverflowError`），范围内的浮点按 IEEE 最近值舍入。含 NA 的整数或布尔数据直接导出会抛出 `DTypeError`（`TypeError`）。

## 用法

```py
from volas import (
    DataFrame, Series, read_csv, to_datetime, TimeFrame, Timestamp,
)
```

下面按 volas 的公共接口顺序说明：先介绍 `DataFrame` 类，再介绍它的实例方法、静态方法、其他类和顶层包函数；最后列出其余**与 pandas 兼容**、行为相同的 API。（从 `volas` 导入的顶层名字，例如 `read_csv`，书写时不带 `volas.` 前缀。）

### DataFrame(data, columns=None, index=None, time_frame=None, cumulators=None, dtype=None, window=None, max_lookback=None, *, nan_to_na=None, nan_policy="propagate", ignore_na=True, window_basis="observations", skipna=True, min_count=1)

`DataFrame` 提供**与 pandas 兼容的 API**。如果你熟悉 `pandas.DataFrame`，上手 volas 基本不需要重新学习。不同之处在于：volas 由 Rust 内核驱动，运行时不依赖 pandas。

<!-- doc-example: illustrative -->
```py
df = read_csv('stock.csv')
```

可以用 `[]`，也就是 **pandas 式索引**（Python 中的 `__getitem__`），取出更低维的切片。除了用 `colname`（`DataFrame` 的列名）索引，也可以用 `directive` 索引。

<!-- doc-example: illustrative -->
```py
df[directive]                  # 返回一个 Series

df[[directive0, directive1]]   # 返回一个 DataFrame
```

下面是 `[directive]` 最基本的用法：

```py
df = DataFrame({'close': [5, 6, 7, 8, 9]})

df['ma:2']

# 0   <NA>
# 1    5.5
# 2    6.5
# 3    7.5
# 4    8.5
# Name: ma:2, dtype: float64
```

得到的是 `"close"` 列上的 2 周期简单移动平均。

#### 参数

- **data** `dict[str, list | np.ndarray] | DataFrame` 列数据，为以下之一：
  - 一个 **dict**，把每个列名映射到等长的序列或 NumPy 数组（`float`、`int`、`bool`、`datetime64` 或 `string`）；序列按列表的规则校验，掩码数组中被屏蔽的单元格成为缺失值。
  - 另一个 volas **`DataFrame`**，此时会被拷贝（如同 `pandas.DataFrame(df)`）。

  整张 pandas 或 Arrow 表请通过专门的 [`DataFrame.from_pandas`](docs/zh-CN/interop.md#dataframefrom_pandaspdf---dataframe) / [`DataFrame.from_arrow`](docs/zh-CN/interop.md#dataframefrom_arrow) 桥接。字典里的 Arrow 数组会复制为列，`Series.from_arrow` 也接受 `pyarrow.ChunkedArray`。如果要附加 [`DatetimeIndex`](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html)，用 `to_datetime` 解析某一列，用 `set_index` 把它提升为索引，再用 `tz_localize` / `tz_convert` 打上时区标记。参见[时区](#时区)。
- **index** `Optional[list | np.ndarray] = None` 每行一个标签；datetime 标签必须严格递增且不含 NaT，整数和字符串标签必须唯一但不限制顺序。无效标签在构造、`set_index`、`read_csv(index_col=...)` 或 `from_pandas` 的最早入口抛出 `ValueError`。
- **columns** `Optional[list[str]] = None` 选择并排列要保留的列。DataFrame 源与 `df[[...]]` 共用投影事务：有效指令在首次请求时计算，结果保留为普通数据列；任一条目无效时源不变，异常也与投影相同。构造器在成功且源帧自投影后未被修改时才回写缓存；`index=` 回调的写入会保留。dict 源只接受已存在的键，缺失键抛 `KeyError`。空 list 保留零列；重复身份会被拒绝，缺失列绝不会被静默填充。
- **time_frame** `Optional[str | TimeFrame] = None` 若设置，则把它变成一个在该 bar 间隔上**支持 tf 累积**的 DataFrame：给定的各行是该 frame 下的 bar，每行以所在周期的**起点**为标签，最后一行是**正在形成**的 bar——之后 `append` 进来、落在它所在周期内的更细 bar 会折叠进这一行（这一行不能已经包含那根 bar）。需要一个 `DatetimeIndex`。参见[实时累积](#实时累积一个-tf-aware-dataframe)。
- **cumulators** `Optional[dict[str, str]] = None` 折叠时使用的逐列聚合器覆盖（例如 `{'amount': 'sum'}`），仅在与 `time_frame` 同时使用时才有意义。默认采用 OHLCV 语义（`open`=first、`high`=max、`low`=min、`close`=last、`volume`=sum；其他列默认 `last`）。字典的每个**值**为以下之一：
  - `'first'`——桶内第一个值
  - `'last'`——桶内最后一个值
  - `'max'`——最大值
  - `'min'`——最小值
  - `'sum'`——求和
  - `'count'`——有效单元格个数（含有效 NaN 与正负无穷），返回 `int64`

  实时折叠与批量 `cumulate` 共用 `skipna=True`、`min_count=1` 和 `nan_policy="propagate"`。默认跳过 NA，参与量不足时输出 NA。有效 NaN 默认传播，正负无穷按值参与。`count` 统计有效单元格。导入时用 `nan_to_na` 覆盖来源的 NaN 分类，持久指令的递推和有限窗分别使用 `ignore_na` 和 `window_basis`。
- **dtype** `Optional[str] = None` 构造时把每一列都转换为这一个 dtype（例如 `'float32'`），与 pandas 的 `DataFrame(data, dtype=...)` 相同。
- **window** `Optional[int] = None` 把它变成一个**有界滚动窗口** frame，只暴露最后 `window` 行（参见[有界滚动窗口](#有界滚动窗口)）。需要配合 `max_lookback`。
- **max_lookback** `Optional[int | list[str]] = None` **与 `window` 同时必填**（且只在有 `window` 时有效）：可见行之前保留的隐藏 margin 行数，以及该 frame 能精确计算的 directive（参见[有界窗口能计算什么](#有界窗口能计算什么)）。传一个**指标 directive 列表**即为**声明**它们：margin 取其预热和续算所需行数的最大值（例如 `['atr:14', 'ma:50']` → margin 50），每个声明的 directive 在构造时基于全部给定行计算并缓存——滑动累加类或递归类指标（`ma`、EMA、Wilder 平滑、累积线等）只能以这种方式计算。传一个 **int** 则只给出 margin，不声明任何 directive。原始数据列（`'close'`）也是合法的列表项：它的 lookback 为零，并保持为数据列。未知名字 / 笔误（`'ma50'`）和空列表会被拒绝；列名与 frame 中某个数据列相同的 directive（数据列 `macd` 旁的 `'macd:'`）同样会被拒绝：请先重命名该数据列再声明。

### 有界滚动窗口

传入 `window=` 可把 frame 限制为最后 `window` 行。这正是实盘 / 神经网络输入所需的形态：你可以永远地 `append` bar，但内存始终**有界**——frame 保留最后 `window + max_lookback` 行（且至少 `max_lookback + 2` 行，使重发的最后一行能从它前一行的状态续算）；当保留行数达到其两倍时，把头部丢回到这个数量，摊还每根 bar O(1)。它计算的每个指标都与喂入相同行的无界 frame **逐位一致**，不论经历多少次丢弃、重发、缺失值或写入。

<!-- doc-example: setup
bars = sample_bars()
seed, feed = bars.iloc[:300].cumulate('15m'), [bars.iloc[i:i + 1] for i in range(300, 600)]
history, stream, one_minute, new_candle_1m = bars.iloc[:300], feed, bars.iloc[:-1], bars.iloc[-1:]
model = np.sum
-->
```py
# 一个有界的 30 行窗口；margin 大小由你声明的指标推导而来。
wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])

for bar in feed:            # 可以永远运行；内存不增长
    wf.append(bar)          # 把一根 1m bar 折叠进正在形成中的 15m bar
    wf.fulfill()            # 刷新缓存的 atr:14 尾部（O(lookback)）
    if wf.ready:            # 已预热：30 行都有完整的历史
        x = wf[['close', 'atr:14']].to_numpy('float32')   # 30×2 的特征窗口
```

所有面向行的接口——`len`、`shape`、`index`、索引（`[]` / `.iloc` / `.loc` / `.iat` / `.at`）、`head` / `tail`、聚合、`to_numpy`、`to_csv`、`to_pandas`、`repr`——都**只**显示这 `window` 行；margin 永远不可见。

#### `ready`——窗口是否已预热？

`ready` 只有在仍声明的每个 directive 在每个可见行上都已度过预热期时才为 `True`，预热按它读取的完整（非缺失）行计数，即每个声明列的首个有效值位于第一个可见行或更早的位置。任何声明列无法恢复精确续算所需的历史时，`ready` 为 `False`。append 或赋值产生声明列的首个有效值时，frame 就会记录它的位置，无论是否读取过该列，因此 `ready` 只取决于数据，与读取列的时机无关。这个记录在裁剪历史行和之后出现缺失值时仍然保留，改写产生它的那一行则会撤回它。有界 frame 的缓存列产生首个有效值之前，每次新增行都会刷新它，代价与新增行数成正比；之后 append 不再刷新该列，`ready` 以 O(1) 维护。该列无法读取的输入（超过 2^53 的 int64）会在下一次读取时报错，之前各行的值仍然计入。声明列被成功覆盖为数据列后会退出这项检查。如果没有剩余声明，`ready` 恒为 `True`。读取新鲜值前仍需 `fulfill()`。

```py
wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])
wf.ready          # False——第一个可见行上还没有 atr:14 的值
...               # append 直到预热完成
wf.ready          # True ——窗口首行位于 atr:14 的首个有效值处或之后
```

**无界** frame（没传 `window=`）没有预热契约，**恒为 `True`**。

#### 有界窗口能计算什么

有界窗口只持有最近的行，因此只在能精确计算的地方计算指标。每个 directive 属于三种**历史类别**之一（由命令表统一定义）：**第 1 类**只依赖一个尾部窗口、没有滑动累加器（`roc`、`llv`、`maxindex`、`willr`、`psy`、`close > open` 等）；**第 2 类**依赖尾部窗口上的滑动累加器（`ma`、`wma`、`boll`、`stddev`、`cci`、`mfi`、`linearreg` 等）；**第 3 类**依赖之前的每一行——递归、累积线或无界计数（EMA、Wilder 平滑、`obv`、`increase` 等）。一个 directive 取其各组成部分中最高的类别。

- **声明的 directive**（`max_lookback=[...]`）在构造时基于完整历史计算并缓存。递归类 directive 的**检查点（checkpoint）**与追加续算使用同一份状态，保存每个有状态节点的内核状态、最后完整输入行及输出环。检查点随丢弃头部而前移，写入后从检查点重放整个 directive。默认观测时钟下缺失行输出 NA，递归状态停留在上一观测行，预热期间则保存原始输入行。声明的观测窗口会保留各阶段续算所需的观测，即使对应行已经移出 frame。声明的链式表达式（`'ema:5@(rsi:5)'`、`'ema:3 - ema:5'`、`'close > ema:20'`、`'ema:2@(maxindex:2)'`、`'close-ma:5+obv'`）在追加、压缩和可见行写入后仍与完整历史精确一致，带 `time_frame` 的窗口也一样。`crsi`、`stoch_momentum` 以及选择任意均线类型的复合均线命令也保存各阶段的续算状态，可直接声明在窗口 frame 上。
- **构造之后才请求的 directive**（`wf[d]`、`wf[[...]]`、`wf.exec(d)`）须属于第 1 类，且回看长度在 `max_lookback` 内。观测时钟下，即使回看长度符合约束，稀疏列也可能需要更早的有效观测。请求会使用保留行及其前导历史，所需观测已被丢弃时会抛出 `ValueError`。可以在构造时声明该 directive，或在有足够历史的无界 frame 上计算。第 2 类和第 3 类须在窗口构造时声明。对已声明的 directive，`exec` 会提示读取它的列。

```text
ValueError: cannot compute 'ema:10' on this windowed frame: each of its values depends on every row before it, and the frame keeps only its last 50 rows. Declare it when constructing the frame — DataFrame(data, window=30, max_lookback=[..., 'ema:10']) — and read its column df['ema:10'], or compute it on an unbounded frame.
```

把一个 frame 复制进窗口（`DataFrame(df, window=..., max_lookback=...)`）时，它携带的缓存列只有在窗口能精确保持时才会保留（在 margin 之内，且不是没有携带状态能覆盖的递归）；否则构造报错。

递归 `mavp` 的检查点会保留尚未使用的周期，有限价格的中间计算溢出时也可精确续算。参见[检查点与刷新成本](docs/directives.md#refresh-cost)。`rsv` 首个完整观测窗口之前的结果全部为 `volas.NA`。参见[指标参考](docs/indicators-volas.md)。

整列赋值（`wf['x'] = values`，标量、数组或与可见行对齐的 Series）只写入可见行。隐藏余量中的历史精确转换为新值的 dtype，精度无法无损容纳时抛出 `PrecisionLossError`（`ValueError`），超出定宽范围时抛出 `OutOfBoundsError`（`OverflowError`），类型不兼容时抛出 `DTypeError`（`TypeError`），新列的隐藏行填为缺失。若有缓存 directive 已过期，覆盖窗口中的缓存列前须先调用 `fulfill()`。

由另一个 frame 的尾部构造的窗口（`DataFrame(df.iloc[-50:], window=..., ...)`）会从该尾部携带的状态继续其中的递归列：append 时精确。它的检查点与前导行保留了所需的历史，因此写入可见行之后仍能精确重算。

#### `fill_into(out, columns=None)`——写入预分配数组

`fill_into(out, columns=None, *, na_value=None) -> None`

`fill_into` 把可见行的值直接写进你预先分配的 NumPy 数组，导出无需随行数或列数增长的临时存储。每次成功调用都登记 NumPy 数组的可写借用。解析等价的 directive 拼写时可能分配内存，通过内建列表和元组之外的序列传入 `columns` 时，会对提供的列名取一次快照。

契约：

- **只导出已存在的列**。先通过 `name = wf['atr:14'].name` 生成指标列并取得存储的确切列名，在实盘循环中用该名称或 `df.columns` 中的名称选择列。等价的 directive 写法仍指向同一列。在 `max_lookback=['atr:14']` 中声明的 directive 会在构造时缓存，`fill_into` 直接读取列的原生存储。
- **`out`** 必须是 `float32` **或** `float64` 二维数组，形状**严格等于** `(len(df), k)`，其中 `k` 是导出的列数（尊重 strides，非连续、反向或 Fortran-order 视图也可）。形状或 dtype 不符会报错。选中列的可见整数或 datetime 纪元纳秒值仅在目标能精确容纳时写入（`float64` 为 `±2**53`、`float32` 为 `±2**24` 内的所有整数均精确；超出范围除非目标能精确表示，否则抛出 `PrecisionLossError`，即 `ValueError`，数组保持原样）；有限浮点值向 `float32` 写入时若超出范围则抛出 `OutOfBoundsError`（`OverflowError`），范围内保持 IEEE 最近值舍入。`fill_into` 直接写这块数组，所以它必须可写：只读数组（`np.broadcast_to` 视图、`flags.writeable = False`）、内存不是按整元素对齐排布的数组（紧凑结构体的字段、从奇数偏移读出的缓冲区），或通过两个下标到达同一元素的数组（零步长或互相重叠的步长，`np.lib.stride_tricks.as_strided` 可造出），会抛 `ValueError`，数组保持原样。
- **`columns`** 按顺序选择要导出的列（默认全部列）。**字符串列没有浮点含义、会被拒绝**——在 `columns=` 里只列出数值列以排除它。
- 缺失单元格默认写为 `NaN`。`na_value` 只填充 NA 槽。
- `append` 之后缓存指标是脏的，所以**先 `fulfill()` 再 `fill_into()`**——带着未刷新的 directive 列导出会报错。

```py
import numpy as np

wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])
atr = wf['atr:14'].name               # 把声明的 directive 的列名读回来：缓存的 directive 以
                                      # 规范化形式存储（这里是 'atr:14'，但例如 'MA: 5' → 'ma:5'），
                                      # 不一定等于你传入的字符串
COLS = ['open', 'high', 'low', 'close', atr]    # k = 5 个特征

# 整个运行期复用同一块 buffer——形状 (window, k)，即模型的输入张量。
buf = np.empty((30, len(COLS)), dtype=np.float32)

for bar in feed:
    wf.append(bar)
    wf.fulfill()                      # 导出前刷新 atr 的脏尾部
    if not wf.ready or len(wf) < 30:
        continue                      # 预热中：指标未生效 / buf 还不是 (30, k)
    wf.fill_into(buf, columns=COLS)   # 把 30×5 窗口直接写进 buf
    prediction = model(buf)           # 每根 bar 都喂给模型同一块内存
```

> **形状提示。**形状是按 `len(df)` 严格匹配的，而 `len(df)` 在**预热期会增长**（1、2、……直到 `window`），之后才稳定在 `window`。`ready` 只说明指标，因此上面的循环同时等待 `len(wf) == window`，此后固定的 `(window, k)` buffer 必然适配。若要在预热期导出，就把 `out` 调成当前的 `len(df)`。

`fill_into` 并不限于 windowed frame——在普通 frame 上它同样导出整个逻辑视图；只是有界窗口下「复用一块 buffer」最有价值。

[pandas 与 Arrow 构造入口](docs/zh-CN/interop.md#dataframefrom_pandaspdf---dataframe)。

### df.exec(directive: str, dtype=None, na_value=None, *, nan_policy="propagate", ignore_na=True, window_basis="observations") -> np.ndarray

求值给定的 directive，并返回其值的 NumPy ndarray。这是一次纯粹的**无状态**求值——绝不修改 frame（不创建列，也不读写任何缓存）。

结果的导出规则与 `series.to_numpy` 完全相同：**dtype** `DTypeLike | None = None` 是导出的 NumPy dtype（支持任意 NumPy dtype 说明符或对象），**na_value** 是每个缺失单元格的取值。含缺失真值的布尔结果（例如 `'close > ma:20'` 的预热行）会抛错，除非用其中之一说明缺失单元格是什么。仅限关键字的 **nan_policy**（默认 `"propagate"`，可选 `"omit"` / `"raise"`）、**ignore_na**（默认 `True`，控制递推节点）和 **window_basis**（默认 `"observations"`，可选 `"rows"`，控制有限窗节点）设置本次求值的输入策略。

```py
# 只计算，不触碰 frame
df.exec('ma:20')
df.exec('close > ma:20', na_value=False)
```

`df[directive]` 与 `df.exec(directive)` 的区别在于
- `df[directive]` 会把结果创建为列并缓存（append 之后增量刷新），而 `df.exec(directive)` 每次都重新计算且不改动 frame；需要缓存后的 ndarray 时，用 `df[directive].to_numpy()`
- `df[directive]` 还能接受其他索引目标（列名、列表、布尔掩码、切片），而 `df.exec(directive)` 只接受合法的 **volas** directive 字符串
- `df[directive]` 返回 `Series` 或 `DataFrame` 对象，而 `df.exec(directive)` 返回 [`np.ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)

### df.get_column(key: str) -> Series

按 `key` 直接取列，返回一个 `Series`，并且**绝不触发计算**。`df[key]` 会把未知 key 当作指标 directive 解析并执行；`get_column` 只读取已经存在的列，不存在就抛 `KeyError`。当列名来自外部数据（CSV 表头、用户输入、配置）时，请优先使用它，避免像 `"ma:5"` 这样恰好长得像 directive 的列名悄悄触发计算。它属于列读取：`append` 之后变为过期（stale）的缓存指标列会先被刷新再返回，与 `df[key]` 一致。

```py
df = DataFrame({'close': [5, 6, 7, 8, 9]})

df.get_column('close')
# 0    5
# 1    6
# 2    7
# 3    8
# 4    9
# Name: close, dtype: int64
```

### df.append(other: DataFrame | Row | dict) -> DataFrame

把 `other` 的行就地追加到调用者末尾，返回同一个 `DataFrame`，并尽可能把 `DatetimeIndex` 应用到新追加的行上。如果原 `DataFrame` 必须保持不变，请先 `copy()`。

`other` 可以是 `DataFrame`、`Row`，或一个**标量 bar dict**——把一根 bar 写成 `{列名: 值}`，并把该 bar 的时间戳放在 key == 索引名的位置（`RangeIndex` 会自增）。dict 形态是更快的实时路径——它把 bar 直接组进帧，不构造每根 bar 的 1 行 `DataFrame`：

<!-- doc-example: illustrative -->
```python
df.append({'time_key': ts, 'open': o, 'high': h, 'low': l, 'close': c, 'volume': v})
```

dict 中没有给出的数据列，就是这根 bar 在该列上的缺失值，与 `DataFrame` / `Row` 形态的 bar 完全一致；出现未知 key 则报错。缓存的指标列无需提供——它们会自动补齐并刷新。

如果调用者是一个**带 tf**的 DataFrame（用 `time_frame` 构建的，或者 `cumulate` 的结果），`append` 会把细 bar **折叠**进当前未收口的周期，用累积结果**替换最后一行**。重发最新一根细 bar 会替换该 bar，较早的时间戳会抛出 `ValueError`。落在之后周期的 bar 会开启新的一行。一次追加多根细 bar 时，任一根被拒绝，整批均不写入。同周期追加若抛出 `MemoryError`，帧、缓存指标和未收口周期保持原样，可以重试同一根 bar。参见[实时累积](#实时累积一个-tf-aware-dataframe)。

`append` 是惰性的：它不会重算新行上的指标列。这些列会保持过期（stale），直到对指标**列**的读取刷新它们，或调用 `df.fulfill()`（见下文）。

### df.cumulate(time_frame: TimeFrame | str, cumulators: dict | None = None, *, skipna=True, min_count=1, nan_policy="propagate") -> DataFrame

把 `DataFrame` 累积（重采样）到更粗的 `time_frame`，返回一个新的 `DataFrame`。需要一个 `DatetimeIndex`。若目标周期与源 frame 相同，则比较每个数据列的有效聚合规则：相同就复制数据列并保留未收口周期的细 bar，不同则在变更前报错；省略覆盖项仍采用 OHLCV 默认规则。缓存指标列不携带到结果。累积和实时翻期所需的缓冲区无法预留时，抛出 `MemoryError`。

- **time_frame** `TimeFrame | str` 目标 bar 间隔，例如 `TimeFrame.m5` 或 `'5m'`。参见 [TimeFrame](docs/zh-CN/cumulation.md#timeframe)。
- **cumulators?** `dict[str, str] | None = None` 逐列聚合器覆盖（例如 `{'amount': 'sum'}`）。默认采用 OHLCV 语义（`open`=first、`high`=max、`low`=min、`close`=last、`volume`=sum；其他列默认 `last`）。字典的每个**值**为以下之一：
  - `'first'`——桶内第一个值
  - `'last'`——桶内最后一个值
  - `'max'`——最大值
  - `'min'`——最小值
  - `'sum'`——求和
  - `'count'`——有效单元格个数（含有效 NaN 与正负无穷），返回 `int64`
- **skipna?** 仅限关键字 `bool = True`：默认跳过桶内的 NA；设为 `False` 时，桶内出现 NA 会使该桶结果为 NA（`count` 仍统计有效单元格）。
- **min_count?** 仅限关键字 `int = 1`：产生非 NA 结果所需的最少参与单元格数；参与数不足时输出 NA（`min_count=0` 时空求和为 `0`）。
- **nan_policy?** 仅限关键字 `Literal["propagate", "omit", "raise"] = "propagate"`：控制有效浮点 NaN 的处理方式——默认 `"propagate"` 传播 NaN，`"omit"` 排除有效 NaN，`"raise"` 遇到有效 NaN 时抛出 `ValueError`。正负无穷作为有效值参与。

```py
# 从 1 分钟 K 线到 5 分钟 K 线
five_minute = one_minute.cumulate('5m')
fifteen_minute = one_minute.cumulate('15m')

five_minute.append(new_candle_1m)
# 5 分钟 DataFrame append 一分钟蜡烛之后，会自动聚合为 5 分钟

fifteen_minute.append(new_candle_1m)
# 这样我们可以很方便地用 1 分钟数据，来生成 5 分钟和 15 分钟的测试数据集
```

详见[累积与 DatetimeIndex](docs/zh-CN/cumulation.md#累积与-datetimeindex)。

### df.fulfill() -> None

就地批量刷新每个已缓存指标列过期的尾部，每列耗时 `O(lookback + 新行数)`，返回 `None`。所有列都成功后才提交。任一列刷新失败时，frame、已有视图与内存预算均保持调用前的状态。

由于 `append` 是惰性的，缓存有两种方式变回最新：

- **读取指标列**——`df['ma:20']` 或 `df[['ma:20', 'rsi:14']]`——在访问时只自动刷新这些列过期的尾部，所以列读取总是最新且廉价。单列与多列形式行为完全一致。
- **其他所有读取**——`to_numpy()`、`.iloc` / `.loc` / `.at`、归约（`sum` / `mean` / `max` / `describe` / …）、`to_csv`、`repr` 等——**不会**自动刷新；当 frame 处于过期状态时它会**报错**，提示你先调用 `fulfill()`。这是刻意为之：半更新的 frame 失败即报错，而不是静默返回过期值；而且重算（有界）的成本时机由你掌控——这对延迟敏感的实时路径很重要。

<!-- doc-example: setup
df, new_bar = bars.iloc[:-1], bars.iloc[-1:]
-->
```py
df['ma:20']              # 缓存并读取 20 周期 SMA（最新）
df.append(new_bar)       # 惰性：新行的 ma:20 现在过期
df['ma:20']              # 列读取只自动刷新尾部（又变最新）

df.append(new_bar)       # 再次过期
df.fulfill()             # 批量刷新每个已缓存列的尾部
df.to_numpy()            # 现在已刷新（过期时批量读取会直接报错）
```

### df.is_computed(name: str) -> bool

判断列 `name` 是不是 **directive（计算）列**——即由 directive 派生、由 `fulfill` 刷新的列（例如 `df['rsi:14']`），而不是你每根 bar 自己提供的原始数据列。`name` 不是列时抛 `KeyError`。

用它来区分这两类列，例如只导出原始列：

```py
df['ma:5']                                              # 物化一个 directive 列
df.is_computed('ma:5')                                  # True
df.is_computed('close')                                 # False
raw = [c for c in df.columns if not df.is_computed(c)]  # ['open', 'high', 'low', 'close', 'volume']
```

[DataFrame / Series / Row 导出与互操作](docs/zh-CN/interop.md#dfto_numpydtypenone-na_value---npndarray)。

显式 NumPy 导出在解析共同目标 dtype 前保留每列的源表示和时间单位，逐列转换有效槽并在目标中填充缺失值；规则和示例见[互操作指南](docs/zh-CN/interop.md#numpy-逐列目标转换)。

### 复制与 pickle

`df.copy()`、`copy.copy(df)` 和 `copy.deepcopy(df)` 得到同一种独立副本：数据、缓存的 directive 列（仍然是缓存列，仍然增量刷新）以及 time-frame / 窗口状态都被保留。缓冲区采用写时复制，因此在任意一方被写入之前，复制的代价只有 O(列数)。

`pickle` 可将受支持的状态带过进程边界（`multiprocessing`、`joblib`、磁盘缓存）。反序列化得到的 frame 保留数据、dtype、索引（类型、名字与时区）、time frame（包含未闭合周期的细粒度 bar）、窗口和缓存的 directive 列。向原对象和恢复后的对象追加相同的 bar，得到逐位相同的值。`Series`、`Row` 和 `Timestamp` 会连同索引、标签和时区一起被 pickle。`volas.NA` 和 `TimeFrame` 经过 `pickle`、`copy.copy`、`copy.deepcopy` 之后仍是同一个对象，所以含有 `NA` 的单元格列表可以被复制和 pickle。即使 `df.head(k)` 或 `df.iloc[:k]` 截取的前几行里某些缓存 directive 仍处于预热期，也可以 pickle 往返，并在追加后继续计算这些列。Python 解码后，volas 会检查记录格式、dtype、布局及缓存状态，并为恢复所需内存做预算检查。[恢复与异常](docs/dataframe-api.md#copying-and-pickling)

```py
import copy, pickle

df['ma:5']                                   # 缓存一个 directive
clone = pickle.loads(pickle.dumps(df))       # 例如发送给工作进程
clone.is_computed('ma:5')                    # True——仍是缓存列，仍会刷新
assert clone.equals(df) and copy.deepcopy(df).equals(df)
assert pickle.loads(pickle.dumps(volas.NA)) is volas.NA
```

volas 使用第 9 版 pickle 状态格式。升级格式时，从源数据重新生成持久化数据与计算缓存。只加载可信来源的 pickle，因为 Python 会先执行外层 pickle 协议，再由 volas 校验状态。

### 实时累积——一个 tf-aware DataFrame

在**实时**流式场景中，给 DataFrame 指定一个 `time_frame`，再把更细的 bar `append` 进去，而不是每个 tick 都重新累积整段历史。`df.cumulate(tf)` 会返回这样的 frame（正在形成的周期保持 live）；也可以用 `DataFrame(data, time_frame=..., cumulators=...)` 直接构建（需要 DatetimeIndex）。

frame 会把**未收口周期**的各根 bar 单独保存在一个小 DataFrame 中，它的最后一行就是这些 bar 的累积结果。在一个带 tf 的 frame 上：

- **df.append(bar)** 把 bar 加入未收口周期，并用该周期的累积结果**替换正在形成的最后一行**（`df.iloc[-1]`）。与最新一根细 bar 时间戳相同的 bar 会替换该 bar，较早的时间戳会抛出 `ValueError`，frame 保持原状。落在之后周期的 bar 会开启新的一行。
- 因此，一根与 frame **自身**时间框相同、以周期起点为时间戳的 bar（例如交易所在 `15m` K 线形成期间反复推送的快照），在未收口周期仅保留这一根 bar 时会**整行替换最后一行**。
- **构造时的最后一行就是正在形成的 bar。** `DataFrame(data, time_frame=...)` 把它作为未收口周期的第一根 bar，所以落在它所在周期内的更细 bar 会折叠进这一行，而不会再开一行同标签的新行。
- **df.iloc[-1]** 是当前（仍未收口的）周期——live bar。
- **df[directive]** / **df.exec(directive)** 在包含形成中那一行的累积 frame 上计算指标——惰性、读时计算：一次 `append` 只把它们标记为过期，下一次读取只重算尾部。
- **df.cumulate(target)** 必须是源 frame 的整数倍（例如 `5m→15m`，而非 `5m→7m`；一周或 3 天的 bar 不会嵌套进月 / 年）；相同周期按现有数据列比较有效聚合规则：相同则复制并保留未收口周期的细 bar，不同则在变更前报错；缓存指标列被丢弃。

```py
df = history.cumulate('5m')   # 带 tf 的 5m frame（history 更细，例如 1m）
for bar in stream:            # 每个 `bar` 是一个更细的 DataFrame
    df.append(bar)            # 折叠进正在形成的 5m bar
    df['macd']                # 在累积 frame 上计算的指标（刷新它的尾部）
    df.iloc[-1]               # live 的、仍在形成中的 bar
```

volas 无法得知你的各行数据是怎样产生的，因此依赖下面两条约定，并且**不做**校验：

- **bar 以周期起点为标签**：`17:00`–`17:14:59` 的 `15m` bar 标为 `17:00`，绝不是周期终点。以终点时间标注的数据需要先自行平移。
- **构造时的最后一行不能已经包含之后要 append 进来的更细 bar。** 在 `17:09:30` 取到的 `15m` 快照，再 append `17:05` 的 1m bar，这一分钟就会被计入两次。如果要用更细的 bar 继续一根尚未收口的 bar，请用 `cumulate` 从更细的历史数据构建 frame——这样它的未收口周期恰好保存着这些更细的 bar。

详见[累积与 DatetimeIndex](docs/zh-CN/cumulation.md#累积与-datetimeindex)。<a id="read_csv"></a>

### read_csv(path, sep=None, delimiter=None, header=True, parse_dates=None, index_col=None, na_values=None, keep_default_na=True, tz=None, date_unit=None, *, nan_to_na=None) -> DataFrame

读取 CSV 并逐列推断 `DataFrame` 的 dtype。读回 volas 导出的文件时，适用[CSV 往返规则](docs/zh-CN/interop.md#csv-往返)。

- **path** `str | os.PathLike` CSV 文件路径——字符串或任意 `os.PathLike`（例如 `pathlib.Path`）。
- **sep?** `str | None = None` 字段分隔符必须是单字节字符，双引号、回车和换行均会抛出 `ValueError`。省略 `sep` 和 `delimiter` 时使用逗号。
- **delimiter?** `str | None = None` 字段分隔符，指定时优先于 `sep`。
- **header?** `bool = True` `True`（或省略）把第一行当作表头；`False` / `None` 表示无表头（列被命名为 `'0'`…`'n-1'`）。每个显式列名首次出现时保留原名，后续重复列依次使用可用的数字后缀，避开所有显式列名。例如，`a,a,a.1` 读作 `a,a.2,a.1`，`index_col='a.1'` 选中第三列。空表头在显式列名确定后使用 `Unnamed: {position}`（从零计数），如有冲突再加后缀。
- **parse_dates?** `list[str] | None = None` 要按文本解析成 datetime 的列名。`NaT` 文本按大小写不敏感的方式读作缺失，全缺失的声明列仍保留 datetime dtype。日历文本与十进制纪元文本含有非零亚纳秒位时抛出 `PrecisionLossError`，同时越界时也适用。
- **index_col?** `str | int | None = None` 在解析日期后，将指定列名或位置的列移入索引。`False` 与 `None` 保留所有列，并使用从零开始的位置索引。`True` 抛出 `ValueError`。文件只有表头时返回空的 int64 索引，声明为日期时返回空的 `DatetimeIndex`。受支持的索引 dtype 含缺失标签时抛出 `ValueError`。
- **na_values?** `str | list[str] | None = None` 自定义缺失标记，按解引号后的字段精确匹配。首尾空白属于数据，数字和 bool 在去掉首尾空白后解析。空字段（含 `""`）始终是缺失。
- **keep_default_na?** `bool = True` 将内置缺失标记与 `na_values` 取并集。设为 `False` 时仍识别空字段及自定义标记。未被选作缺失标记的浮点 NaN 文本默认有效。
- **nan_to_na?** 仅限关键字 `bool | None = None`：设为 `True` 时将解析后的有效 NaN 转为 NA；默认（`None` 或 `False`）保留有效 NaN。
- **tz?** `str | tzinfo | None = None` `index_col` datetime 的时区（时区名、`zoneinfo.ZoneInfo` 或任意 `tzinfo`）：一个*naive*日期字符串按 `tz` 读入（存为 UTC，索引被标记为 `tz`，`'UTC'` 也不例外，因此索引是 tz-aware 的）。该列也可以同时列在 `parse_dates` 里。参见[时区](#时区)。接受以下之一：
  - 一个固定 UTC 偏移，例如 `'+08:00'` / `'-05:00'`
  - 一个精确大小写的规范 IANA 时区键，例如 `'America/New_York'` / `'Asia/Shanghai'` / `'UTC'`（不接受 `'america/new_york'` 等大小写别名）
- **date_unit?** `str | None = None` 把 `index_col` 当作此单位下的 epoch 数值、按其文本精确读取（绝对 UTC；带小数的十进制 epoch 文本须精确到纳秒，尾随零可接受，超出纳秒精度的非零小数抛 `PrecisionLossError`；此时 `tz` 只设置显示时区）。为以下之一：
  - `'s'`——秒
  - `'ms'`——毫秒
  - `'us'`——微秒
  - `'ns'`——纳秒

操作系统拒绝访问的文件会抛出对应的 `OSError` 子类（与 `open` 一致）：文件不存在是 `FileNotFoundError`，还有 `PermissionError`、`IsADirectoryError`，并带有 `errno` 和 `filename`（`df.to_csv(path)` 同样如此）；内容格式错误则抛出 `ValueError`。

<!-- doc-example: illustrative -->
```py
from volas import read_csv

df = read_csv('klines.csv')                        # RangeIndex
df = read_csv('klines.csv',
              parse_dates=['time_key'],            # 解析成 datetime
              index_col='time_key')                # -> DatetimeIndex
df = read_csv('data.tsv', sep='\t', header=False,  # 无表头 -> '0'..'n-1'
              na_values=['NA', 'null'])
```

### to_datetime(obj, unit='ns', format=None, *, errors='raise', nan_to_na=None) -> Series

将数字 epoch 或时间文本转换成 datetime Series。NA 保持缺失。`nan_to_na=True` 可在解析前将有效 NaN 转为 NA。浮点 epoch 用 `to_datetime` 解析，原生浮点列的 datetime `astype` 会抛出 `TypeError`。

- **obj** 要转换的值：数值 epoch、datetime 字符串，或已经是 datetime 的 `Series`（原样返回）。
- **unit?** `str = 'ns'` 用于**数值**输入的 epoch 单位（亚单位的小数部分会被保留，和 `pd.to_datetime` 一样）。为以下之一：
  - `'s'`——秒
  - `'ms'`——毫秒
  - `'us'`——微秒
  - `'ns'`——纳秒（默认）
- **format?** `str | None = None` 为**字符串**输入指定 `strftime` / `strptime` 格式，`None` 时自动推断。偏移量（`%z` / `%:z`）使值成为绝对时刻，可用 `Z` 表示 UTC，也可以直接接下一个格式字段。省略的日期字段取 `1900-01-01` 的对应值，省略的时间字段取零，`%I` 未配 `%p` 时按上午解析。两位年份在 69 处分界。`%s` 读取有符号的 epoch 秒，`%f`（以及自动推断、`%.f` / `%+` 的小数秒）读取秒的小数部分（`.5` 为半秒）：前九位及任意尾随零按精确值接受，第 10 位起含非零数字时抛出 `PrecisionLossError`（`ValueError`，`errors="coerce"` 下置为 NA），省略整秒时仍保留小数秒。`%f` 格式化时只输出六位，会截去亚微秒部分。要保留纳秒，请在完整日期、时间及所需的时区偏移格式中使用 `%9f` 或 `%.f`。`%Z`（时区*名字*）抛出 `ValueError`，请改用数字偏移量。
- **errors?** 仅限关键字 `Literal["raise", "coerce"] = "raise"`。`"raise"` 在遇到有效 NaN 时抛出 `InvalidCastValueError`（`ValueError`），有非零亚纳秒位时抛出 `PrecisionLossError`（`ValueError`），解析失败时抛出 `ValueError`。`"coerce"` 将这三种情况标记为 NA。日历文本与十进制纪元文本同时超出精度及范围时优先报告精度损失。其余越界纪元（含 `±inf`）在两种模式下均抛出 `OutOfBoundsError`（`OverflowError`）。选项校验先于单元格解析。
- **nan_to_na?** 仅限关键字 `bool | None = None`：设为 `True` 时，在解析前将输入中的有效 NaN 转为 NA。

带偏移（`…+08:00`）的字符串和数字 epoch 表示绝对瞬时。偏移可以跟在时间或日期之后（`2024-01-01+08:00`）。设为索引后，先用 `tz_localize('UTC')` 锚定瞬时，再用 `tz_convert` 选择显示时区。无偏移的字符串保留原挂钟字段，需要按当地挂钟时间解读时可直接使用 `tz_localize(zone)`。参见[时区](#时区)。

<!-- doc-example: setup
df = DataFrame({'time': [1704187800, 1704187860], 'close': [100.0, 100.5]})
-->
```py
from volas import to_datetime

# 把 epoch 秒列解析成 datetime，再设为索引
df['time'] = to_datetime(df['time'], unit='s')
df = df.set_index('time')                       # -> DatetimeIndex
df = df.tz_localize('UTC').tz_convert('America/New_York')  # 保留瞬时，调整显示时区
```

如果只需要针对 `int64` epoch 列的精确 cast（NumPy / pandas 的 `astype` 惯用法），请改用 `df.astype({'time': 'datetime64[s]'})`（浮点与 `int32` epoch 会抛出 `TypeError`，请使用 `to_datetime`）。

### directive_stringify(directive: str) -> str

得到 `directive` 的规范全名，也就是 volas 实际缓存时使用的列名。命令名会小写化，每个参数写成它的取值，默认参数 / series 会被省略，以节省空间。同一指令的所有写法只对应一个名字。

```py
from volas import directive_stringify

directive_stringify('kdj.j')
# 'kdj.j'

directive_stringify('kdj.j:9,3,2,100@high,close,close')
# 'kdj.j:,,2,100@,close'

# 命令名大小写不敏感，并规范化为小写；默认参数被省略
directive_stringify('MACD:12,26')
# 'macd'

# 参数写成它的取值
directive_stringify('ma:05')
# 'ma:5'
```

### directive_lookback(directive: str) -> int

得到 `directive` 的回看（lookback）周期，即指标产出有效结果之前所需的最少先前数据点数量。

```py
from volas import directive_lookback

directive_lookback('ma:20')
# 19

directive_lookback('boll')
# 19（默认周期 20）

# 复合 directive：lookback 会在嵌套表达式间累加。
# repeat:5 需要额外 4 个点，boll.upper（周期 20）需要 19 -> 23
directive_lookback('repeat:5@(close > boll.upper)')
# 23
```

### 其余与 pandas 一致的 API

下面列出的接口沿用对应的 `pandas` 用法；需要遵守[索引与选择](#索引与选择)中的严格标签约束，以及列表之后说明的 [NA 模型差异](#已知的-pandas-差异volasna-模型)。

<!-- doc-example: illustrative -->
```py
# --- DataFrame：元数据 ----------------------------------------------------
df.columns / df.shape / len(df) / df.dtypes      # dtypes -> dict
df.index                          # 行标签，作为一个 NumPy 数组（tz-aware 索引导出为 UTC 瞬时）
col in df ; for col in df         # 成员判断 / 迭代列名
df.tz / df.tz_localize(tz) / df.tz_convert(tz)   # DatetimeIndex 的 tz；见“时区”

# --- DataFrame：选择 ------------------------------------------------------
df[col]                           # -> Series
df[[col, ...]]                    # -> DataFrame
df[bool_mask]                     # -> DataFrame（过滤行；mask = Series | ndarray）
df.iloc[...] / df.loc[...] / df.at[label, col] / df.iat[i, j]
df.head(n=5) / df.tail(n=5)

# --- DataFrame：重塑与 dtype ----------------------------------------------
df.drop([label, ...], axis=0)     # 按标签删行（axis=1 -> 删列）
df.dropna(how='any') / df.sort_index(ascending=True) / df.reset_index(drop=False)
df.rename({old: new}) / df.astype({col: dtype}) / df.set_index(col)
df.astype({col: 'datetime64[s]'})  # 精确 int64 epoch -> datetime（单位 s|ms|us|ns；浮点与 int32 请用 to_datetime）
df.copy() / df.equals(other) / df.to_csv(path=None, ...)

# --- DataFrame：写入 ------------------------------------------------------
df[col] = scalar | array | Series          # 增加 / 替换一列（按位置）
df.loc[mask, col] = value ; df.iloc[i, j] = value ; df.at[label, col] = value

# --- Series ---------------------------------------------------------------
s.name / s.dtype / len(s) / s.tz / s.index
s.to_list()
s.iloc[...] / s.loc[...]
s + s, s - 1, -s, ...             # 逐元素算术（等长的数组 / list 按位置配对）
s > 0, s == t, s != t, ...        # 比较 -> bool Series
s & t, s | t, ~s, s ^ t           # 逻辑 -> bool Series
s.sum() / s.mean() / s.min() / s.max() / s.std(ddof=1) / s.var(ddof=1) / s.median()   # 跳过缺失
s.shift(n=1) / s.diff(n=1) / s.fillna(v) / s.ffill() / s.bfill()           # 见“缺失值”：NA 保持 dtype
s.isna() / s.notna() / s.dropna() / s.equals(t)
```

#### 窗口运算（`rolling` / `expanding` / `ewm`）——仅为兼容性而存在

> **这套接口是为了让 pandas 里的研究 / 标注代码可以原样迁移。它不是计算指标的推荐方式，也不应该进入实盘交易系统**：窗口结果只是普通 Series，不进入 directive 缓存，也**不会**被 `append()` / `fulfill()` 增量刷新；每来一根新 bar，都要完整 `O(n)` 重算一次。请优先使用等价 directive（`df['ma:20']`、`df['median:30']`、`df['stddev:20']`、…）：同样的内核，还能享受缓存和逐 bar `O(lookback)` 刷新。

<!-- doc-example: illustrative -->
```py
s.rolling(window, min_periods=None, center=False, *, skipna=True, min_count=1, nan_policy="propagate")   # int 窗口；min_periods 默认等于 window
s.expanding(min_periods=1, *, skipna=True, min_count=1, nan_policy="propagate")
s.ewm(com=|span=|halflife=|alpha=, min_periods=0, adjust=True, ignore_na=False, *, nan_policy="propagate")  # 只能选择一种衰减写法
# Rolling / Expanding（pandas 语义：跳过 NA，由 min_periods 控制有效窗口）：
.count() .nunique()                                 # -> int64 Series（原生 NA）
.sum() .mean() .median() .min() .max()
.var(ddof=1) .std(ddof=1) .sem(ddof=1) .skew() .kurt()
.quantile(q, interpolation='linear') .rank(method='average', ascending=True, pct=False)
.first() .last() .corr(other) .cov(other, ddof=1)     # first / last 保留 dtype
.mean() .sum() .var(bias=False) .std(bias=False) .corr(other) .cov(other, bias=False)  # Ewm
```

滚动相关系数在方差仍为正规数、交叉乘积已下溢时仍可恢复。指数加权和的中间值溢出后，衰减或抵消可使后续结果恢复到有限值。指数加权矩在递推中保留带权中心的舍入余项和极小新权重的贡献，因此相邻浮点数不会放大方差或丢失负相关，且即使方差舍入为零，标准差和相关系数仍可返回可表示的结果。均值、无偏方差、标准差和协方差在连续缺失行中保持上次结果。`ignore_na=False` 时，下一笔有效观测使用衰减后的旧权重，即使权重本身已小于 float64 的表示范围。详见[窗口中心矩](docs/indicator-inputs.md#centred-moments)。

零列帧保留行数。等差索引的步长切片保持隐式标签，按行创建结果所需的内存无法预留时抛出 `MemoryError`。输入声明的长度（`range`、零步长 NumPy 数组、类的 `__len__`、pickle 状态）不会被直接用来预留内存：所需存储超过宿主物理内存时，在分配任何内存之前抛出 `MemoryError`，并写明字节数。由 Python 或 NumPy 代为展开的内容（按单元格列出的序列、`object` 数组的值、掩码数组的掩码）同样先准入，字符串按其持有的文本计费。

`center=True` 会把每个窗口标在中心位置，因此会读取相对于标签而言的**未来** bar。这正是标注流程（labeling pass）需要的，也正是实盘信号绝不能做的；volas 在这里只为前者提供支持。

基于时间的窗口（`rolling('5min')` / `timedelta`）是刻意不支持的。多时间框计算请维护**两个带 tf 的 DataFrame**（见[累积](docs/zh-CN/cumulation.md#累积与-datetimeindex)），并把每根 bar 都 `append` 到两者上；这才是受支持的逐 bar `O(lookback)` 设计。用窗口算术模拟更粗时间框，会在每根 bar 上重算全部内容。

未提供的 pandas 成员（因为与 volas 模型冲突）：`apply` / `agg` / `pipe`（每个窗口执行任意 Python）、`win_type`、`step`、`on`、`closed`、`method`、`ewm(times=...)`、`ewm.online()`——`append()` + directive 已经覆盖了流式用例。

#### 已知的 pandas 差异（`volas.NA` 模型）

少数 API **有意**偏离 pandas，因为 volas 原生存储缺失值为 [`volas.NA`](#缺失值volasna)（没有 `object` dtype，也不会静默提升到 float）：

- **`shift` / `diff` / `fillna` 及同类方法**保持列的 dtype——缺失值是 `volas.NA`，而不是把一个 int/bool/str 列提升到 float/object。Series 的 `//` 在两侧均为整数类型时保留运算的整数超类型，仅在同一行被除数有效且除数为有效的零时将整列提升为 `float64`。缺失的被除数与零配对时仍为缺失值。
- **比较** 有 NA 操作数时返回 Bool NA。有效 NaN 仅在不等比较时返回真。布尔读掩码只选择真行，布尔写入遇未知掩码报错。
- **存储保留 dtype。** `to_list()` 用 `volas.NA` 表示各 dtype 的缺失单元格。普通浮点 NumPy 数组把 NA 和有效 NaN 都编码为 NaN。含 NA 的整数或布尔数据直接导出会抛出 `DTypeError`（`TypeError`）。见 [导出规则](docs/zh-CN/interop.md#numpy-逐列目标转换)。

NumPy 的归约函数就是 Series 的同名方法：`np.sum(s)`、`np.mean(s)`、`np.min(s)`、`np.max(s)`、`np.prod(s)`、`np.any(s)`、`np.all(s)` 与 `s.sum()` 等一样跳过缺失值，`np.std(s)` / `np.var(s)` 是总体形式 `s.std(ddof=0)` / `s.var(ddof=0)`（NumPy 的默认 `ddof`；方法本身默认样本形式 `ddof=1`）。这些方法接受 NumPy 传入的 `axis=None` 或 `0`、`dtype=None`、`out=None`、`keepdims=False`，其它取值会报错。二元运算符的任意一侧都可以是等长的一维数组、list 或 tuple（按位置配对），结果是 `Series`：`s + arr`、`arr + s`、`s > arr`、`np.float64(2) * s`；按名字调用的 ufunc（`np.sqrt(s)`、`np.isnan(s)`）取出数值并返回数组。`series.to_pandas(dtype_backend='numpy_nullable')` 导出为 `pandas.Series`，与 `df.to_pandas` 对该列的导出一致。

`DataFrame` 的归约（`sum` `prod` `mean` `median` `var` `std` `sem` `skew` `kurt` `min` `max` `any` `all`）默认对每一列归约（`axis=0`：结果是以列名为索引的 Series），`axis=None` 则像 pandas 3 一样把所有单元格归约成一个标量，所以 NumPy 的归约函数可以作用于 frame：`np.sum(df)` 是所有单元格之和，`np.std(df)` 是所有单元格的总体标准差（`df.std(axis=None, ddof=0)`）。两种形式读取同样的列——数值列和 bool 列，跳过文本列和 datetime 列；`axis=None` 在这些列的公共 dtype 中归约它们的单元格：整数求和保持 `int64`（溢出会报错），float64 无法精确容纳的整数会报错。`count`、`nunique`、`idxmax`、`idxmin` 和 `quantile` 与 pandas 一样只接受 `axis=0`；不支持按行归约（`axis=1`）。与 Series 的归约一样，它们接受 NumPy 以默认值传入的参数（`dtype=None`、`out=None`、`keepdims=False`），其它取值会报错。`DataFrame.describe()` 将 bool 列按 `0` 和 `1` 纳入数值摘要。浮点 `sum` 和 `cumsum` 将精确和一次舍入到结果 dtype，`prod` 和 `cumprod` 独立保留二进制指数，使中间溢出或下溢后的可表示结果得以恢复。详见 [Series API](docs/series-api.md#floating-point-sums-and-products)。整列均值在有限值的中间和溢出后仍能保留抵消留下的小项。整列、滚动和扩展中位数对中间的两个值取平均。浮点整除在商舍入到整数的边界遵循 NumPy 语义，例如 `1.0 // 0.1` 得 `9.0`。

`nlargest` 和 `nsmallest` 仅选择普通值，并列时保留原顺序。`sort_values` 的 `na_position` 和 `nan_position` 均默认为 `"last"`。两者在同侧时 NA 位于最外侧。`rank` 保留 NA 与有效 NaN。

整列 `corr` 在任一侧的离差平方和接近下溢时按比例缩放。整列 `quantile` 保留无穷端点；插值区间跨越正负无穷时返回 `NaN`。

标量 `replace` 只匹配同类的列，所以 `df.replace(0, 1)` 可以用在同时含有文本列和 datetime 列的 frame 上：`str` 列只匹配文本；datetime 列匹配瞬时（`Timestamp`、`datetime`、`np.datetime64`）或可以读作 datetime 的文本，从不匹配数字；数值列和 bool 列既不匹配文本也不匹配瞬时。`Series.mode()` 按值升序列出并列众数，`DataFrame.mode()` 每列取值最小的众数。Series 的索引访问器支持赋值并读取原 Series 的当前值，`.loc` 和 `.iloc` 赋入的 Series 必须与所选行的标签及顺序一致。单行选择返回保留列类型的只读映射。`clip` 精确保留整数边界，把 `NaN` 边界视为没有边界。 `quantile`、`ewm` 和 `clip` 的实数参数按零维 NumPy 数组中存储的标量读取，布尔 `clip` 边界只适用于布尔列。[标量参数规则](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)float32 列遇到超出其范围的浮点边界或无法精确表示的整数边界时会尝试提升为 float64。文本 `astype('float32')` 遇到超出 float32 范围的数字会报错。bool 列以 `0` 和 `1` 比较边界，只要有一个边界不是 `0` 或 `1`，结果就为 float64，缺失位继续保留。

完整背景——volas 的类型系统为何如此设计、pandas 的问题在哪里、迁移时有哪些坑——参见 [volas vs pandas ——类型系统](PANDAS-DIFFERENCES.md)。

pandas 风格的索引和写入细节分别见：[索引与选择](#索引与选择)和[写入与赋值](#写入与赋值)。

## `directive` 的语法

```
command . sub : args @ series  op  command ...
   |      |     |      |
   |      |     |      └── 操作数列 / 子表达式  (例如 @open, @(boll))
   |      |     └── 逗号分隔的参数              (例如 ma:20, kdj.k:9,3)
   |      └── 子命令                            (例如 macd.signal)
   └── 指标名                                   (例如 ma, macd, boll)
```

#### `directive` 示例

下面是几种常见写法：

<!-- doc-example: setup
df = sample_bars()
-->
```py
# 布林带中轨
#   实际上就是默认 20 周期移动平均
df['boll']

# kdj j 小于 0，返回 bool Series
df['kdj.j < 0']

# kdj %K 上穿 kdj %D
df['kdj.k // kdj.d']

# 5 周期简单移动平均
df['ma:5']

# 基于 open 价的 10 周期简单移动平均
df['ma:10@open']

# 返回包含 5、10、30 周期 ma 的 DataFrame
df[[
    'ma:5',
    'ma:10',
    'ma:30'
]]

# 保留第一、第二个参数默认值，只覆盖第三个参数（macd.signal）
df['macd.signal:,,10']

# 参数如果是嵌套命令或 directive，需要用括号包起来
df['increase:3@(ma:20@close)']

# directive 解析器允许换行和空白，因此也可以这样写：
df['''
repeat
    :   5
    @   (
            close > boll.upper
        )
''']
```

#### 运算符

```
left operator right
```

- `//` —— `left` 是否**上穿** `right`（从下方穿到上方），也就是「金叉」：`df['macd // macd.signal']`。
- `\\` —— `left` 是否**下穿** `right`，即「死叉」。在 Python 字符串里反斜杠必须转义，所以我们写 `'macd \\ macd.signal'`。
- `><` —— `left` 是否穿越 `right`，向上或向下都算。
- `<` `<=` `==` `!=` `>=` `>` ——对同一条记录比较 `left` 和 `right` 的值，返回可含 `volas.NA` 的布尔 Series。
- 算术 `+ - * /`、逻辑 `& | ^`，以及一元 `~`（非）/ `-`（取负）。

指令保留有效 NaN 和正负无穷，比较遵循 IEEE 规则。比较有缺失操作数时返回 `volas.NA`，例如 `close > ma:20` 的预热行。穿越需要相邻两行，当前行已经排除穿越时可以直接返回 `False`。逻辑运算遵循 Kleene 三值逻辑，`False & NA = False`、`True | NA = True`，其余涉及未知真值的情况仍为 `volas.NA`。追加及刷新都会保留未知真值。直接用作行掩码 `df[df['close > ma:20']]` 时只保留 `True` 行并排除 `volas.NA` 行；用于布尔赋值掩码或需要显式指定未知行语义时再调用 `.fillna(False)`。含缺失值的布尔结果在默认 NumPy 导出时会抛错，可指定 `na_value=False`、`dtype='float64'`（缺失为 `NaN`）或 `dtype='object'`（缺失为 `volas.NA`）。详见[指令运算符参考](docs/directives.md#operators)。

`df[directive]` 会把结果**缓存**成真正的列，因此重复读取不再重复计算；`append` 之后再次访问时，它会自动刷新过期尾部。若只想把 directive 计算成 NumPy 数组而**不**缓存，请用 `df.exec(directive)`（见[用法](#用法)）。指令计算和历史回放所需的操作数、结果或续算状态超过内存预算，或预留失败时，会抛出 `MemoryError`。

## 索引与选择

volas 提供 pandas 兼容的标签 / 位置访问子集。行索引可以是 range、`DatetimeIndex`、整数索引，或**字符串索引**。二维索引的全列切片 `:` 和 `::1` 沿用选行结果，连续选行保留缓存指令及其续算状态，空选行也视为连续。显式列投影将选中的缓存列转为数据列，值变换从结果行开始新序列。一个物理数据列占有同一指令身份的所有等价拼写，同一 frame 拒绝 `ema:2` 和 `EMA:02` 这样的重复标签。`drop(axis=1)` 删除缓存指令的输入列时，保留该指令列的现有值并将它转为普通数据列。详见[派生帧](docs/dataframe-api.md#derived-frames)。

<!-- doc-example: setup
df = sample_bars()
label, lo, hi, col, i, j = df.index[5], df.index[5], df.index[9], 'close', 3, 0
-->
```py
df.iloc[2]          # 按位置取一个 Row（row.name 是它的索引标签）
df.iloc[10:]        # 按位置切出一个 DataFrame
df.loc[label]       # 按索引标签取一个 Row
df.loc[lo:hi]       # 闭区间标签切片（字符串索引按字典序）
df.at[label, col]   # 按标签 + 列取一个标量
df.iat[i, j]        # 按位置取一个标量
df.index            # 行标签，作为一个 NumPy 数组（tz-aware 索引导出为 UTC 瞬时）
```

标签切片支持**步长**（与 pandas 一致）：先由（闭区间的）两个边界选出行，再按步长取：`df.loc[::2]` 是每隔一行，`df.loc['a':'e':2]` 是两个标签之间每隔一行。负步长从远端开始走，此时 `start` 是上界：字符串或整数索引上的 `df.loc['e':'a':-1]`（以及 `df.loc[::-1]`），`df.loc[:, ::-1]` 把列倒序。步长为零抛出 `ValueError`。由于 frame 的 datetime 标签只能递增，对 `DatetimeIndex` 的 **frame** 做倒序选择会报错，与 `df.iloc[::-1]` 完全一样（请改为倒序取值：`df['close'].to_numpy()[::-1]`）。

字符串（代码）索引：在字符串列上 `set_index`，再按代码查找：

```py
df = DataFrame({'sym': ['aa', 'bb', 'cc'], 'px': [1.0, 2.0, 3.0]}).set_index('sym')
df.loc['bb']           # 键为 'bb' 的那一行
df.loc['aa':'bb']      # 闭区间、字典序的切片
df.at['cc', 'px']      # 3.0
df.drop(['bb'])        # 按字符串标签删除
```

标签切片按索引标签的顺序进行，与 pandas 一致。整数和字符串标签只要求唯一，因此可以是任意顺序：

- **递增的标签**：选出所有满足 `lo <= label <= hi` 的行；边界不必是索引中的标签；
- **递减的标签**：选出所有满足 `lo >= label >= hi` 的行；
- **其他任何顺序**：按精确标签定位每个边界，选出两个位置之间的行。边界若不是索引中的标签，会抛出 `KeyError`，因为按值比较会选中（在 `df.loc[lo:hi, col] = v` 中则是覆盖）所请求标签之外的行。

```py
df = DataFrame({'x': [20, 0, 10]}, index=[2, 0, 1])
df.loc[0:1]            # 标签为 0 和 1 的两行
df.loc[0:1, 'x'] = 99  # 只写这两行：x == [20, 99, 99]
df.loc[0:5]            # KeyError：5 不是这个无序索引中的标签
```

datetime 索引在所有构造入口都必须严格递增且不能含 NaT；重复、倒序或缺失的标签立即抛出 `ValueError`，不能先构造无效索引再靠 `Timestamp` 边界或排序修复。部分日期切片和单独的年、月键都按完整周期选择行。周期任一端点超出纳秒范围时抛出 `OverflowError`，赋值失败时源数据保持原值。边界的标签类型与索引不符（整数索引配字符串边界、字符串索引配整数边界）时抛出 `TypeError`。

DataFrame 与 Series 的派生结果也遵守同一规则：重复选取同一行会抛出 `ValueError`；逆序切片、`sort_index(ascending=False)` 或按值排序若导致 datetime 标签不再严格递增，也会抛错，源对象保持不变。整数和字符串索引允许倒序及任意顺序，只要标签仍然唯一。

### 与 pandas 的差异（vs pandas）

volas 表面上是 pandas 风格，但它的**类型系统有意不同**，而且差异不只在索引上：缺失值保留原 dtype，没有 `object` dtype，返回值的方法仍返回 `Series`，有损转换会报错，而不是静默退化。**完整对比见 [volas vs pandas ——类型系统](PANDAS-DIFFERENCES.md)：为什么 volas 这样设计、pandas 类型系统的问题在哪里，以及迁移时需要注意什么。**

具体到索引，volas 只支持**单层**、单一同质标签类型。相对于 pandas，volas **不**支持：

- **`MultiIndex`**（分层 / 多层索引），无论在行*还是*列上——列是一个由唯一字符串名组成的扁平列表。
- **任意标签 dtype**——索引只能是 range、datetime（`datetime64[ns]`）、整数或字符串之一。没有 float、categorical、interval、period、timedelta，也没有混合类型 `object` 索引。
- **索引代数**——重索引（reindex）、索引集合运算（并 / 交），以及在合并 frame 时的自动按索引对齐。
- **重复标签**——不支持构造或派生重复标签索引，标签访问始终对应唯一一行。

如果你的工作流依赖以上能力，请继续使用 pandas；volas 面向的是 K 线数据里常见的单层 OHLCV 索引形态。

## 写入与赋值

可以赋整列，也可以写入位置 / 标签 / 布尔选择（底层采用写时复制，copy-on-write）。作为值的 Series 必须带有与 frame 相同的索引（相同的标签），然后按位置配对——volas 从不按标签重新对齐，所以标签不同的 Series 会抛出 `ValueError`。

<!-- doc-example: setup
df = sample_bars()
-->
```py
df['signal'] = 0.0                      # 增加 / 替换一列（scalar | array | Series）
df.iat[3, 0] = 99.0                     # 按位置赋一个单元格
df.at[label, 'close'] = 99.0            # 按标签 + 列赋一个单元格
df.iloc[10:20, 0] = 0.0                 # 一段列切片
df.loc[df['close'] > df['open'], 'signal'] = 1.0   # 掩码列赋值
```

赋给整列的标量按它自己的类型广播：数字、bool、字符串成为对应 dtype 的列，瞬时（`Timestamp`、`datetime`、`date`、`np.datetime64`）成为 datetime 列，`None` 或 `volas.NA` 为现有列保留 dtype，新列推断为全 NA 的 float64。位置必须是整数而不是 bool：`s[True]`、`s.iloc[False]`、`df.iat[True, 0]` 以及 bool 的切片边界或步长（`df.iloc[True:]`、`df.loc[::np.bool_(True)]`）抛出 `TypeError`，而不是读取第 1 行或第 0 行；超出机器字长的位置越界（`IndexError`），超出机器字长的步长与 Python list 一样只走到第一个位置。时长（`np.timedelta64`、`datetime.timedelta`）和 `bytes` 对象不是列的取值：volas 没有 timedelta 或二进制 dtype，两者都会抛出 `TypeError`，而不是被当作裸数字读入。

零维 NumPy `MaskedArray` 整列广播时保留 dtype 和掩码。掩蔽标量在单元格写入、替换和填充时按缺失值处理；作为运算操作数、位置或时间戳时也绝不读取其被屏蔽的值。其 kind 没有 volas dtype 时（complex、`timedelta64`、字节串或 void），掩蔽标量与未掩蔽的一样，在读取掩码之前就抛出 `TypeError`。

把小数写入整数列时会报错，写入 `volas.NA` / `None` 时保留 int dtype 并将单元格标为缺失。写入已缓存的 directive 列会将其转为数据列。如果新数据列的名称会遮蔽本次写入后仍由其他缓存 directive 使用的内建命令，则整次写入抛出 `ValueError`。同一批写入可以同时把命令列和使用它的缓存列转为数据列。 空时间帧通过 `append` 接收带索引的首批行；空 RangeIndex 窗口帧通过整列赋值增加行时会立即压实超出的历史。计数、大小和轴参数遵循 Python 的 `__index__` 协议，Python 或 NumPy 的 bool 值和被遮蔽的 NumPy 标量会抛出 `TypeError`。参见[整数参数](https://github.com/kaelzhang/volas/blob/main/pandas-differences/construction-and-dtypes.md#integer-arguments)。

## 时区

`volas.tz_database()` 返回指定 key 首次使用时的数据来源和 IANA 版本，未使用的 key 会在查询时初始化。同一进程内，每个具名时区在首次初始化时确定规则和导出用的 `ZoneInfo` 对象，清除标准库缓存后也会继续复用该对象。无时区的 `Timestamp` 以构造参数或索引的时区定位墙钟时间。`Timestamp.replace()` 和 `time()` 保留重复时段的 `fold`。多主机部署应在 lockfile 中固定 `tzdata`，在首次使用前设置 `PYTHONTZPATH=""`，更新数据后重启进程。详见[时区数据与部署](docs/cumulation.md#reproducible-timezone-deployment)。

底层统一使用 **UTC 纪元纳秒**存储。用不带时区的时间标签构造 `DatetimeIndex` 时，默认无时区（naive，`tz=None`）。使用带时区的标签或显式本地化时，索引可携带一个**frame 级时区**，决定瞬时如何显示、裸字符串标签如何匹配，以及 `cumulate` 如何对齐日线及更粗周期。时区可以是**固定偏移**（如 `'+08:00'`，成本低，适合 A 股 / 港股），也可以是**具名 IANA 时区**（如 `'America/New_York'`，由 volas 读取当前 Python 的 TZif 数据并支持 DST，适合美股 / 欧洲）。所有 `tz` 参数（`Timestamp(..., tz=)`，`Timestamp`、`DataFrame`、`Series` 的 `tz_localize` / `tz_convert`，以及 `read_csv(tz=)`）都接受时区名、`zoneinfo.ZoneInfo` 或任意 `tzinfo`；具名 IANA 时区键必须在所选数据源中与规范拼写精确区分大小写匹配（在大小写不敏感文件系统上同样拒绝 `'america/new_york'`、`'AMERICA/NEW_YORK'` 等大小写别名，各平台与 `tzdata` 部署行为一致），不是有效时区的名字（拼写错误、大小写别名、像 `'America'` 这样的时区目录、时区文件旁边的其它文件）抛出 `ValueError: unknown timezone ...`。

完整流程如下：先用 `to_datetime` 解析一列，构建 `DatetimeIndex`；再用 `set_index` 提升为索引；最后用 `tz_localize`（把 naive 挂钟*重新解释为*某个时区，瞬时会移动）或 `tz_convert`（保持瞬时不变，只改显示时区）打上时区标记。下面的例子表示美国交易所在 2021-01-04 当地 09:30 开盘，原始数据是一个 naive 本地字符串：

```py
from volas import DataFrame, to_datetime, Timestamp

# 把 naive 的 't' 字符串解析成 UTC 瞬时并设为索引，再用 tz_localize
# 把这个挂钟解释为*纽约本地时间*。瞬时以 UTC 存储（14:30Z），索引按纽约时间显示和匹配。
df = DataFrame({'t': ['2021-01-04 09:30:00'], 'close': [100.0]})
df['t'] = to_datetime(df['t'])
df = df.set_index('t').tz_localize('America/New_York')
df.tz       # 'America/New_York'
df.index    # ['2021-01-04T14:30:00.000000000']  （裸 .index 是 UTC，与 pandas .values 一致）

# 正是 tz 让裸本地字符串能匹配到正确那一行：它会按 df.tz 解析。
df.at['2021-01-04 09:30:00', 'close']   # 100.0

# Timestamp 是带类型、可跨时区比较的标签。同一瞬时在上海是
# 22:30+08:00；无论 df.tz 是什么，它都能匹配：
ts = Timestamp('2021-01-04 22:30:00', tz='+08:00')   # == 纽约 09:30
df.at[ts, 'close']                       # 100.0
ts.value                                 # 它的 UTC 纪元纳秒（int）
ts.tz                                    # '+08:00'

# 整数 epoch：to_datetime(unit=...) 读取单位。epoch 是*绝对*时间：
# 先锚定为 UTC，再按显示需要转换时区。1609770600000 ms == 14:30Z。
e = DataFrame({'t': [1609770600000], 'close': [100.0]})
e['t'] = to_datetime(e['t'], unit='ms')
e.set_index('t').tz_localize('UTC').tz_convert('America/New_York').index
# ['2021-01-04T14:30:00.000000000']

# 带偏移的字符串本身已经表示绝对瞬时；to_datetime 会解析这个偏移：
o = DataFrame({'t': ['2021-01-04T09:30:00+08:00'], 'close': [1.0]})
o['t'] = to_datetime(o['t'])
o.set_index('t').index
# ['2021-01-04T01:30:00.000000000']  （09:30+08:00 == 01:30Z）
```

一个 frame 的时间轴只有两种状态（pandas 模型）：**naive**（未锚定的挂钟，`df.tz is None`）或 **tz-aware**（已锚定，`df.tz` 指向时区，`'UTC'` 也算）。`tz_localize` 用来锚定 naive 轴（移动瞬时以匹配该时区的挂钟）；`tz_convert` 用来把 aware 轴改写到另一个时区（瞬时不变）。两者都会拒绝错误状态，因为转换未锚定挂钟或重新锚定已锚定轴，都可能静默移动真实瞬时：

<!-- doc-example: setup
df = sample_bars()
-->
```py
naive = df                                   # df.tz is None
aware = naive.tz_localize('America/New_York')   # 锚定：瞬时移动，挂钟保持
aware.tz_convert('+08:00')                   # 转换：瞬时保持，挂钟移动
naive.tz_convert('+08:00')                   # TypeError ——先用 tz_localize 锚定
aware.tz_localize('UTC')                     # TypeError ——已锚定；请用 tz_convert
```

`cumulate` 到日线（或更粗）时，会把桶对齐到 frame 的本地交易日；如果使用具名时区，这个对齐具备 DST 意识。裸 `.index` 的 NumPy 导出仍保持 UTC（与 pandas `.values` 一致，NumPy 没有时区槽位）；行的 `.name` 与单元格是 aware `Timestamp`。读回的标签（如 `df.index[-1]`）可以原样用于 `append`：`np.datetime64` / 整数 ns 按帧自身的时区读作 epoch 瞬时。用 `index=df.index` 构造的帧是 naive 的（UTC 瞬时），不会与 aware 帧对齐，需要先恢复时区：`mask.tz_localize('UTC').tz_convert(zone)`。无时区的 `Timestamp` 与 NumPy datetime64 标量和数组按精确瞬时比较，包含超出纳秒存储范围的日期。Datetime 单元格的比较和写入只接受瞬时或日期时间文本，写入时也接受缺失值。NaT 标量（`pd.NaT`、`np.datetime64('NaT')`）是带日期类型的缺失值：在 datetime 列中表示缺失（整列赋 NaT 或仅含 NaT 的列表推断为 datetime 列），而在非 datetime 列上的单元格写入、`append`、混合列表、`fillna`、`where`/`mask`、`replace`、`isin`、算术、位运算与比较中均抛 `DTypeError`（`TypeError`）。单元格操作会在数值转换前拒绝 `Decimal`、复数和时长。带时区且精确到整微秒的 `Timestamp` 按对应的 UTC `datetime` 与 Python `datetime` 判等并计算哈希。夏令时回拨期间的歧义本地 `datetime` 在 `fold=0` 和 `fold=1` 时都判为不等。 `Timestamp` 按自己的时区舍入，目标挂钟时间落在 DST 跳空或重复区间时抛出 `ValueError`。日期时间列按 UTC 舍入。参见[日期时间舍入](docs/pandas-compatibility.md#datetime-rounding)。

## 缺失值（`volas.NA`）

每种 dtype 的有效位独立于数据。缺失单元格读作 `volas.NA`，显示为 `<NA>`。有效 NaN 显示为 `NaN`，正负无穷正常参与算术。

`isna`、`fillna` 和 `dropna` 只处理 NA，`isnan`、`fill_nan` 和 `drop_nans` 只处理有效 NaN。`na_count()` 和 `nan_count()` 分别计数，`count()` 统计所有有效槽。`isfinite()` 排除 NA、NaN 和正负无穷。

```py
from volas import DataFrame, NA

s = DataFrame({'a': [1.5, None, float('nan')]})['a']
assert s.iat[1] is NA
assert s.isna().to_list() == [False, True, False]
assert s.isnan().to_list() == [False, False, True]
assert s.sum(nan_policy='omit') == 1.5
```

数值归约默认跳过 NA，要求至少一个参与值，并传播有效 NaN。先按 `skipna` 和 `min_count` 判定是否输出 NA，传播的有效 NaN 优先于统计量自身所需的最小样本数，例如样本方差的 `ddof + 1` 个观测值。相同顺序适用于协方差与相关系数的配对值。默认空归约输出 NA，`min_count=0` 时空求和及空求积分别输出 `0` 和 `1`。`count` 统计有效位，包含有效 NaN。

**比较与逻辑**。比较中任一操作数是 NA 时，结果为布尔 NA。有效 NaN 按 IEEE 754 比较，只有 `!=` 返回真。`&` / `|` / `^` 的布尔结果遵循 Kleene 三值逻辑，`~NA` 仍为 NA。指令逻辑运算遵循 [Kleene 三值逻辑](#运算符)。布尔掩码只保留条件为真的行，`where` 和 `mask` 在条件未知处输出 NA。`bool(series)` 和 `bool(frame)` 都会抛出 `ValueError`。

整数位运算和一元 `~` 传播缺失值。对位运算，浮点、文本和 datetime 列及这些类型的非缺失标量抛出 `TypeError`，布尔与整数混用也会抛出 `TypeError`。NaT 标量在非 datetime 列上的写入、填充、匹配、算术、位运算与比较均抛出 `DTypeError`（`TypeError`）。详见 [Series 位运算](docs/series-api.md#bitwise-operators)。

NumPy 导出中的目标 dtype 与缺失值填充规则见 [DataFrame.to_numpy](docs/zh-CN/interop.md#dfto_numpydtypenone-na_value---npndarray) 和 [Series.to_numpy](docs/zh-CN/interop.md#seriesto_numpydtypenone-na_value---npndarray)。其他格式见 [导入与导出时的 NA 和 NaN](docs/zh-CN/interop.md#导入与导出时的-na-和-nan)。

## 错误处理

volas 按第一性原理对转换、导入、导出及参数错误分类，并在 `volas.errors` 提供统一基类 `VolasError(Exception)` 及同时继承对应 Python 内置异常（`TypeError` 静态类型/schema 不兼容、`OverflowError` 定宽量级溢出、`ValueError` 精度损失/非法值/解析失败）的领域子类，支持 `except TypeError`/`OverflowError`/`ValueError` 与 `except VolasError`：

| 异常类（`volas.errors`） | 基类 | 触发场景 |
| --- | --- | --- |
| `VolasError` | `Exception` | 所有 volas 领域异常的统一基类。 |
| `DTypeError` | `TypeError`, `VolasError` | 读取任何数据行之前即可判定的静态 dtype、schema 或参数类型不兼容：例如字符串列导出到数值 / bool / 时间目标（`Series` 与 `DataFrame` 一致；需先调用 `to_datetime`）、datetime 列导出到 `timedelta64` 目标、浮点或布尔列导出到 `datetime64` / `timedelta64` 目标、向 `Series.__arrow_c_array__` / `DataFrame.__arrow_c_stream__` 传入与数据不兼容的 Arrow `requested_schema`、含 NA 的整数或布尔列裸导出 NumPy（未提供 `na_value`）、数值/时间目标传入 `str` 或时间目标传入 `int` 等不兼容 `na_value`（含日历与定长 `timedelta64` 跨族不匹配）、浮点列用 `astype('datetime64[...]')` 或 datetime 列用 `astype('float64')` / `astype('float32')` 转换，或不支持的标量/列类型。 |
| `UnsupportedDTypeError` | `DTypeError`（`TypeError`, `VolasError`） | 不支持的外部或请求 dtype / schema 类型，例如 `from_arrow` 收到不支持的 Arrow 列类型（如 `duration('s')`、`w:64`）或无法识别的 dtype 说明符。 |
| `OutOfBoundsError` | `OverflowError`, `VolasError` | 行数、容量或存储布局超出可表示范围，或有效数值超出目标的定宽范围。包括 `±inf` 转整数、定宽整数溢出（`int32` / `int64`）、整数超出 `float16` 有限范围（`±65504`）、有限浮点超出 `float16` / `float32` 范围，以及时间戳单位换算溢出或触碰 `i64::MIN` `NaT` 哨兵。 |
| `PrecisionLossError` | `ValueError`, `VolasError` | 有效数值无法无损表示为目标 dtype：整数写入浮点目标（统一适用于 `astype`、单元格写入、`to_numpy`、`fill_into`、`exec(dtype=)` 与默认导出）以及 datetime 纪元纳秒值导出到浮点目标（`to_numpy`、`fill_into`、默认导出；`astype` 对 datetime → 浮点在 dtype 级抛出 `DTypeError`）仅在目标浮点能精确容纳时才允许（`float64` 在 `±2**53`、`float32` 在 `±2**24`、`float16` 在 `±2**11` 内的所有整数均精确；在目标有限范围内需超过 53 / 24 / 11 位有效位时报错，例如 `2**60` → `float64` 被接受而 `2**53 + 1` 报错；整数超出 `float16` 有限范围 `±65504` 则抛出 `OutOfBoundsError`）；以及非整数浮点（如 `1.5`）精确转换为整数目标、时间单位换算产生亚单位余数（输入与导出/`na_value` 均适用）。范围内的浮点值向更窄浮点目标转换时保持 IEEE 最近值舍入（超出范围抛出 `OutOfBoundsError`），`-0.0` 转整数为 `0`。 |
| `InvalidCastValueError` | `ValueError`, `VolasError` | 有效数值因非量级、非精度原因在目标定义域中非法，例如有效浮点 `NaN` 转换为整数或 `bool` dtype（`astype('bool')` 与 `to_numpy(dtype='bool')` 一致），或将非 ASCII 文本写入 NumPy `S` 字节串目标。 |
| `DirectiveError` | `ValueError`, `VolasError` | directive 异常的基类（`DirectiveSyntaxError` 表示语法错误，`DirectiveValueError` 表示未知命令/列或非法参数）。 |

其他标准协议异常保持内置类型：缺失标签抛出 `KeyError`，位置越界抛出 `IndexError`，内存分配或预算超限抛出 `MemoryError`，文件系统错误抛出对应 `OSError` 子类（`FileNotFoundError`、`PermissionError`、`IsADirectoryError`）。

### Directive 异常

directive 出错时会抛出有类型的异常。`DirectiveSyntaxError` 和 `DirectiveValueError` 均继承自 `DirectiveError`（同时继承内置 `ValueError` 和 `volas.errors.VolasError`），因此已有的 `except ValueError` 与 `except VolasError` 处理都有效。

```py
from volas import DirectiveSyntaxError, DirectiveValueError

try:
    df['rsi:2,3']                # 参数过多
except DirectiveValueError as e:
    ...                          # 未知命令/子命令、坏参数、坏取值

try:
    df['a >']                    # 格式错误的表达式
except DirectiveSyntaxError as e:
    ...                          # 消息里带有错误的行 / 列
```

既不是 frame 的列、也不是内置命令的名字同样抛出 `DirectiveValueError`（而不是 pandas 对缺失列抛出的 `KeyError`），并且消息保留你写下的拼写（列名区分大小写，`Close` 不是 `close`）：

```py
df['Close']   # DirectiveValueError: "Close" is neither a column nor a built-in command
```

一个 directive 最多嵌套 128 层（每个括号组、`@(...)` series 组、一元运算符和二元运算符各算一层），最多包含 4096 个节点。真实的 directive 远低于这两个上限；超出时抛出 `DirectiveSyntaxError`，而不会耗尽栈。

Python 选择会检查布尔 Series 的索引对齐，并读取 NumPy MaskedArray 的有效性掩码；相等检查比较索引标签，拒绝混合无时区与有时区的 datetime 索引。构造器的 `columns=` 与 `df[[...]]` 共用指令投影事务；显式 NumPy dtype 的 `na_value` 在目标类型中填充，时间目标仅接受匹配的时间/时长类型并按目标单位精确换算（拒绝 `str`/`int` 填充、`datetime` → `timedelta64` 导出及浮点/布尔 → `datetime64`/`timedelta64` 导出，抛出 `DTypeError`）。参见[选择规则](docs/pandas-compatibility.md#indexing--selection)与[互操作](docs/interop.md)。

## 内置指标

`relative_vigor` 在批量计算和追加续算中都会恢复一侧或两侧加权均值因抵消而舍入为零的比值。`iii` 在中间商下溢时仍保留可表示的资金流，BRAR 保留溢出价差抵消后的次正规余项。TSI 与 Mass Index 的价差溢出时，双层 EMA 仍从前导 NaN 之后开始预热。[指标数值运算](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)

有限输入处于极端量级时，通道中点、加权价格、资金流比值、基于 ATR 的通道宽度及方向与波幅类指标仍返回可表示的结果。EFI、EMV、ASI、WAD、加速带、SAR 和 SAREXT 的中间项超出范围时，仍可恢复可表示的结果。EMV 在计算箱体比率时保留次正规成交量的精度，在除以箱体比率时保留次正规中点差的精度。`change` 先求价差再相除，以保留微小的涨跌幅。ATR 在长时间横盘时保留衰减尾数，Keltner 用仍在递推的 EMA 和 ATR 形成上下轨，再舍入到 float64。Supertrend 用仍在递推的 ATR 形成跟踪轨。Keltner 通道宽度支持翻倍时会溢出的有限倍数。WVAD 和使用 AD 收盘位置的指标保留次正规价差。WVAD 的商下溢时会保留指数，直到乘上成交量后再读出结果。详见[指标数值运算](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)。BOP、CHOP、MIKE 和 BBI 保留次正规价格贡献。CHOP 可对超出 float64 范围的比值取对数，KST 在平滑超量程的单根变化率时保留其指数。VR、Vortex、BRAR 和 Relative Vigor 在比值一侧舍入为零时也会恢复可表示的结果。RSI、IMI、±DI 和 ULTOSC 保留可表示的微小百分比。窗口求和、CMF、Relative Vigor、SWMA 和 DKX 可恢复溢出中间项抵消后显露的小量。WMA（含 MA 与 MAVP 类型 2）、窗口均值、布林带均值、线性回归指令、CORREL、BETA 和窗口偏度在恢复中间溢出时保留可表示的小项。AD 收盘位置资金流和 EMA 种子也保留抵消后显露的小项。布林带、ALMA 和带倍率的标准差同样支持极端量级。

有限输入的中间量超出范围时，整列方差和协方差仍可恢复可表示的结果。协方差和相关系数保留大项抵消后显露的小交叉乘积。整列和窗口中心矩、`dev` 及 `cci` 保留均值的低位信息，适用于相差一个 float64 间距的输入。二次幂无损缩放且缩放后的算式能在工作精度内分辨结果时，线性回归指令和 CORREL 保留普通算式的舍入。参见[中心矩](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#centred-moments)。 CORREL 宽指数回退遇到相同方差时，直接用共同方差作分母。

价格与成交量的乘积下溢时，加权价格和资金流比值仍可恢复。中心矩、窗口协方差和指数加权离散度在极端量级下也保留可表示的结果。蜡烛形态在有限价格造成实体、影线或全幅的中间计算溢出时，仍能给出相应的形态信号。详见[指标输入与运算规则](docs/indicator-inputs.md)。

有限价格之间的差值溢出时，RSI、CMO、Connors RSI、StochRSI、TSI、SMI、Relative Vigor、BRAR 和 beta 仍返回可表示的结果。Connors RSI 还保留极端收益率的排序，周期为 1 的 EMA 和 EFI 直接采用当期输入。BETA 在收益率溢出或交叉矩严重抵消时恢复可表示的斜率，KST 和 Coppock 在内部变化率溢出时恢复可表示的结果，Relative Vigor 信号线也能从内部比值溢出中恢复。随机动量、TSI、TRIX、Mass Index、肯特纳通道宽度、递归 PPO 和 NATR 在长期衰减后仍保留可表示的比值。[指标运算规则](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) 完整 directive 参考见 [INDICATORS.md](INDICATORS.md)，其中覆盖 Volas 独有指标、内置统计命令，以及与 TA-Lib 兼容的 directive。

# 参与与反馈
欢迎提 issue、指标请求、benchmark 挑战和 PR——参见 [CONTRIBUTING.md](CONTRIBUTING.md)，并通过 [issue](https://github.com/kaelzhang/volas/issues/new/choose) 选择合适的模板提交。最有价值的反馈是关于 API 设计和 [benchmark 方法论](docs/benchmark-faq.md)的。如果你在 Python 里搭建实时 OHLCV / 技术指标流水线，欢迎 star 本仓库，关注新增指标、benchmark 结果与发布。

# 许可证与面向开发者
[MIT](LICENSE)。开发者说明、本地构建命令、依赖分组和 benchmark 报告指引都在 [DEVELOPMENT.md](DEVELOPMENT.md) 中。
