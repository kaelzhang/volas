# 累积与时间周期

[返回 README](../../README.zh-CN.md) · 本页是 [README](../../README.zh-CN.md) 的一部分：累积（`cumulate`、实时 tf-aware DataFrame）与 `TimeFrame`。

## 累积与 DatetimeIndex

假设有一个 csv 文件，里面是某只股票的 1 分钟 K 线数据：

<!-- doc-example: setup
rows = """2020-01-01 00:00:00,329.4,331.6,327.6,328.8,14202519
2020-01-01 00:01:00,330.0,332.0,328.0,331.0,13953191
2020-01-01 00:02:00,332.8,332.8,328.4,331.0,10339120
2020-01-01 00:03:00,332.0,334.2,330.2,331.0,9904468
2020-01-01 00:04:00,329.6,330.2,324.9,324.9,13947162
2020-01-01 00:04:00,329.6,330.2,324.8,324.8,13947163
2020-01-01 00:05:00,325.0,327.8,324.8,327.6,10448427""".splitlines()
csv_path = 'kline_1m.csv'
open(csv_path, 'w').write('\n'.join(['date,open,high,low,close,volume', *rows]) + '\n')
-->
```py
csv = read_csv(csv_path)

print(csv)
```

```
                  date   open   high    low  close    volume
0  2020-01-01 00:00:00  329.4  331.6  327.6  328.8  14202519
1  2020-01-01 00:01:00  330.0  332.0  328.0  331.0  13953191
2  2020-01-01 00:02:00  332.8  332.8  328.4  331.0  10339120
3  2020-01-01 00:03:00  332.0  334.2  330.2  331.0   9904468
4  2020-01-01 00:04:00  329.6  330.2  324.9  324.9  13947162
5  2020-01-01 00:04:00  329.6  330.2  324.8  324.8  13947163
6  2020-01-01 00:05:00  325.0  327.8  324.8  327.6  10448427
```

第二条 `00:04` 记录覆盖第一条。

普通 DataFrame 的 datetime 索引必须严格递增且不含 NaT，不能存储上面的重复时间戳；先在原始数据中为每个时间戳保留最终记录，再将 date 提升为索引。Python 的实时重发通过 `append` 进入，沿既有替换 / 折叠规则保持 frame 标签合法；Rust 侧由 `volas::time::FormingBar`（`fold_bar` / `rollover` / `refold`）统一维护实时形成柱。

首条聚合行使用目标索引名。进入下一周期时保留当前聚合的索引名。

在原始数据中为每个时间戳保留最终记录后，读取整理好的 csv，并把 `date` 列解析为 `DatetimeIndex`：

<!-- doc-example: setup
del rows[4]
open(csv_path, 'w').write('\n'.join(['date,open,high,low,close,volume', *rows]) + '\n')
-->
```py
df = read_csv(
    csv_path,
    parse_dates=['date'],
    index_col='date'
)

print(df)
```

```
                      open   high    low  close    volume
date
2020-01-01 00:00:00  329.4  331.6  327.6  328.8  14202519
2020-01-01 00:01:00  330.0  332.0  328.0  331.0  13953191
2020-01-01 00:02:00  332.8  332.8  328.4  331.0  10339120
2020-01-01 00:03:00  332.0  334.2  330.2  331.0   9904468
2020-01-01 00:04:00  329.6  330.2  324.8  324.8  13947163
2020-01-01 00:05:00  325.0  327.8  324.8  327.6  10448427
```

此时，这个 data frame 已经带上了 [`DatetimeIndex`](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html)。

但它还不是 5 分钟 K 线；需要显式累积：

```py
df_5m = df.cumulate('5m')

print(df_5m)
```

现在得到的是 5 分钟 K 线：

```
                      open   high    low  close    volume
date
2020-01-01 00:00:00  329.4  334.2  324.8  324.8  62346461
2020-01-01 00:05:00  325.0  327.8  324.8  327.6  10448427
```

`cumulate` 默认采用 OHLCV 语义：`open`=first、`high`=max、`low`=min、`close`=last、`volume`=sum；**其他列默认回退为 `last`**。可以用 `cumulators=` 覆盖某列的聚合器。最常见的场景是非 OHLCV 列本应求和，却会默认成 `last`，例如成交额（`amount`）列：

```py
with_amount = df.copy()
with_amount['amount'] = with_amount['close'] * with_amount['volume']
with_amount.cumulate('1h', cumulators={'amount': 'sum'})
```

支持的聚合器包括 `first`、`max`、`min`、`last`、`sum` 和 `count`。其中 `count` 对任意输入 dtype 返回 `int64`（统计有效单元格，含有效 NaN 与正负无穷）；其余聚合器保持列 dtype。

`time_frame` 可以是字符串标签，也可以是 `TimeFrame` 常量；完整列表见 [TimeFrame](#timeframe)。

#### bar 标签是周期起点

每个时间框都落在一个**固定网格**上。被累积出来的 bar 会以所在周期的网格**起点** 作为标签，即使第一根原始 bar 是在周期中途才到。一根 `15m` bar 如果第一笔 tick 在 `09:07`，它的标签仍然是 `09:00`，绝不会是 `09:07`；因此 volas 的 bar 会与交易所 K 线以及 pandas `resample`（`label='left'`）完全对齐。

各时间框的网格原点如下：日内时间框锚定在该索引所属（带时区的）交易日**午夜**——`15m` bar 起于 `:00`/`:15`/`:30`/`:45`，`4h` bar 起于 `00:00`/`04:00`/…；`1d` 起于午夜；`1w` 起于**周一**；`3d` 使用从 Unix 纪元开始的连续网格；`1M` / `1y` 起于日历月 / 年。

跨越夏令时切换时，**日内**时间框在这张本地网格上按真实瞬时分桶：回拨（fall-back）重复出现的挂钟小时会成为两根 bar，标签是两个不同的瞬时（2026-11-01 的 `America/New_York` 中，`1h` 时间框有一根 `01:00-04:00` bar 和一根 `01:00-05:00` bar，与 pandas `resample('1h')` 完全一致）；被拨快（spring-forward）跳过的网格点，其 bar 从跳空结束的瞬时开始。没有重复任何网格点的回拨留在同一根 bar 内（那天 `00:00` 的 `2h` bar 跨越三个真实小时）。**日及更粗**的时间框保持本地民用日历：25 小时的回拨日是一根 `1d` bar，标签为当地午夜（午夜本身被跳过时，取当天第一个真实瞬时）。已经开始的一天不会被重新打开：回拨把挂钟拨回到午夜之前时（`America/St_Johns` 在 `2009-11-01 00:01` 拨回 `2009-10-31 23:01`），重复出现的前一晚那段时间属于新的一天，因此按时间顺序的 bar 永远不会退回上一个周期。实时折叠与 `cumulate` 的分桶完全一致。

传给 `DataFrame(data, time_frame=...)` 的各行遵循同一规则：volas 要求每行的标签都落在周期网格上。未对齐的行请先用 `df.cumulate(tf)` 重采样。网格上的标签既可能代表 bar 的起点也可能代表终点，因此以周期**终点**标注的数据在构造前必须先向前平移一个周期。

在**实时**流式场景中，不应该每个 tick 都重新累积整段历史。更自然的做法是让当前 5 分钟 bar 保持*正在形成*的状态，并随着更细 bar 到来而更新。**带 tf 的 DataFrame** 正是为此设计：它仍然是普通 DataFrame（读列、跑 directive、切片都一样），只是 `append` 会把更细 bar **折叠**进正在形成的 bar，而不是新增一行。用 `df.cumulate('5m')` 或 `DataFrame(data, time_frame='5m')` 构造后，实时循环只剩下：

| 步骤                           | 调用                      |
| ------------------------------ | ------------------------- |
| 创建一个 `5m` frame            | `cum = df.cumulate('5m')` |
| 喂入下一根更细的 bar           | `cum.append(bar)`         |
| 读取当前正在形成的 bar         | `cum.iloc[-1]`            |
| 在该 frame 上读取指标          | `cum['macd']`             |

#### 看着正在形成的 bar 长大

从上面的 1 分钟 `df` 出发，一根一根构建 5 分钟 frame。先用 `00:00` bar 播种，再折叠进 `00:01`。对这根 OHLCV bar 和默认选项，`DataFrame(df.iloc[0:1], time_frame='5m')` 显示相同的初始 bar。两根细 bar 都落在同一个 `00:00`–`00:05` 窗口内，所以 frame 仍然只有**一**行，也就是那根正在形成的 bar（`high` 涨到 `332.0`，`close` 到 `331.0`，`volume` 已求和）：

```py
cum = df.iloc[0:1].cumulate('5m')   # 用 00:00 bar 播种 5m frame
cum.append(df.iloc[1:2])            # 折叠进 00:01（同一个 5m 窗口）

print(cum)
```

```
             open   high    low  close    volume
date
2020-01-01  329.4  332.0  327.6  331.0  28155710
```

再折叠进 `00:02`、`00:03` 和 `00:04`，这个窗口就填满了。那一行正在形成的 bar 此时就是 **已完成**的第一根 5 分钟 bar，和之前一次性 `df.cumulate('5m')` 打印出来的第一行完全一致：

```py
for i in range(2, 5):
    cum.append(df.iloc[i:i + 1])

print(cum)
```

```
             open   high    low  close    volume
date
2020-01-01  329.4  334.2  324.8  324.8  62346461
```

现在折叠进 `00:05`。它会开启**下一个**窗口，于是 `00:00` bar 定型，一根新的、正在形成的 bar 开始；frame 增长到两行，`cum.iloc[-1]` 就是那根新的、仍在形成的 `00:05` bar：

```py
cum.append(df.iloc[5:6])

print(cum)
```

```
                      open   high    low  close    volume
date
2020-01-01 00:00:00  329.4  334.2  324.8  324.8  62346461
2020-01-01 00:05:00  325.0  327.8  324.8  327.6  10448427
```

下面两个性质让它适合实时数据流：

- **指标是惰性的，并且读取时保持最新。** `append` 不做任何重算，只把依赖的 directive 列标记为过期（它们的有效行游标落后于 frame 高度）。真正的重算发生在你 **读取** `cum['ema:9']`（或任何 directive）时：只刷新过期尾部，即 `O(lookback)`，不是整列重算；计算对象包含正在形成的那一行，结果与一次性「先累积再计算」逐位相同。（`to_numpy()` 这类批量读取不会自动刷新；请先调用 `cum.fulfill()`，或者直接读取一次 directive。）
- **重发最新一根细 bar 会替换该 bar。**如果时间戳早于最新一根细 bar，`append` 抛出 `ValueError`，frame 保持原状。重发一根与 frame 自身时间框相同的 bar（这里是 `5m`，时间戳为 `00:05`），在未收口周期仅保留这一根 bar 时会替换整行正在形成的 bar。替换时应用折叠选项，因此原样重发也可能改变预聚合种子行的显示值。

API 概览见[实时累积](../../README.zh-CN.md#实时累积一个-tf-aware-dataframe)。

目标周期与源 frame 相同时，`cumulate` 比较每个数据列的有效聚合规则：相同则复制数据列并保留未收口周期的细 bar，不同则在任何变更前报错。省略覆盖项仍使用 OHLCV 默认规则；缓存指标列不携带到结果。

`cumulate` 和实时折叠默认跳过 NA。当参与数低于 `min_count=1` 时输出 NA。有效 NaN 默认传播，也可用 `nan_policy="omit"` 排除，或用 `"raise"` 报错。正负无穷作为有效值参与。 `count` 统计有效位，包含有效 NaN 和无穷。构造实时框架时也可传入 `skipna`、`min_count` 和 `nan_policy`。

`DataFrame(data, time_frame=...)` 的输入是预聚合行，构造时按传入值显示。追加新细 bar 或重发最新 bar 时才应用折叠选项。例如，预聚合种子行的 `volume=2.0` 在 `min_count=2` 时仍显示 `2.0`。原样重发这根唯一的 bar 后，该周期只有一个参与值，因此显示 `NA`。

批量累积会在分配缓冲区前，一并检查已收口结果、未收口的细 bar 和两份聚合检查点所需的内存。无法预留时抛出 `MemoryError`。实时翻期若无法预留新周期行，也会在改变正在形成的周期前抛出 `MemoryError`。

## TimeFrame

`TimeFrame` 表示一个 bar 间隔。凡是 volas 需要重采样的地方都接受它：`df.cumulate` 和 `DataFrame` 的 `time_frame` 参数。它既可以写成 `TimeFrame` 常量，也可以写成等价的**字符串标签**。没有 `TimeFrame(...)` 构造函数；请使用下面的常量或标签字符串。`hv` 指标在 directive 中使用标签；各时间框如何年化，见它的[参考条目](https://github.com/kaelzhang/volas/blob/main/docs/indicators-volas.md#user-content-indicator-hv)。

```py
TimeFrame.m5            # 5 分钟 frame
'5m'                    # 等价的标签字符串，各处都接受

df.cumulate(TimeFrame.m5)     # 与 df.cumulate('5m') 相同
```

支持的时间框（常量 ⇄ 标签）：

| 常量 | 标签 | 对齐 |
| --- | --- | --- |
| `TimeFrame.s1` | `'1s'` | 民用秒。 |
| `TimeFrame.m1` | `'1m'` | 民用分钟。 |
| `TimeFrame.m3` | `'3m'` | 小时内分钟桶，起于 `00`、`03`、`06`、... |
| `TimeFrame.m5` | `'5m'` | 小时内分钟桶，起于 `00`、`05`、`10`、... |
| `TimeFrame.m15` | `'15m'` | 小时内分钟桶，起于 `00`、`15`、`30`、`45`。 |
| `TimeFrame.m30` | `'30m'` | 小时内分钟桶，起于 `00` 和 `30`。 |
| `TimeFrame.H1` | `'1h'` | 民用小时。 |
| `TimeFrame.H2` | `'2h'` | 日内小时桶，起于 `00`、`02`、`04`、... |
| `TimeFrame.H4` | `'4h'` | 日内小时桶，起于 `00`、`04`、`08`、... |
| `TimeFrame.H6` | `'6h'` | 日内小时桶，起于 `00`、`06`、`12`、`18`。 |
| `TimeFrame.H8` | `'8h'` | 日内小时桶，起于 `00`、`08`、`16`。 |
| `TimeFrame.H12` | `'12h'` | 日内小时桶，起于 `00` 和 `12`。 |
| `TimeFrame.D1` | `'1d'` | frame 所在时区下的民用日。 |
| `TimeFrame.D3` | `'3d'` | 锚定 Unix 纪元的连续 3 天桶；不在月边界重置。 |
| `TimeFrame.W1` | `'1w'` | 周一起始的连续周，可跨越月边界。 |
| `TimeFrame.M1` | `'1M'` | frame 所在时区下的民用日历月。 |
| `TimeFrame.Y1` | `'1y'` | frame 所在时区下的民用日历年。 |

每个桶都按 **frame 所在时区的本地挂钟时间**对齐，但存储仍保持 UTC：日内小时桶（`2h`/`4h`/`6h`/`8h`/`12h`）从本地 `00` 开始，按本地小时步进；`3d` 从该时区下的 Unix 纪元日开始，计算连续 3 个本地民用日的桶（不在月边界重置）；`1w` 按本地民用时间从周一开始。因此日 / 周 bar 会跟随本地交易日，而具名时区会让小时桶具备 DST 意识（重复与被跳过的小时见 [bar 标签是周期起点](#bar-标签是周期起点)）。网格始终属于 **frame 自身**的时区：append 到 tf 感知 frame 的 bar 按其瞬时落到这张网格上，与该 bar 自身索引携带的时区无关。


Rust 的 `volas::time::aggregate_period` 要求非空 frame，其受检 DatetimeIndex 严格递增且不含 NaT，所有 bar 须属于同一网格周期。索引类型不匹配时返回 `VolasError::DType`（Python 中为 `DTypeError`，是 `TypeError`）。空周期、标签顺序错误或时区感知状态不兼容等无效输入返回 `VolasError::Value`（Python 中为 `ValueError`）。受检的列归约或分组归约拒绝越界位置。空选择默认返回 `NA`，`CombineOp::Count` 返回 `0`，`CombineOp::Sum` 在 `min_count=0` 时也返回 `0`。`AggSpec` 接受 `CombineOp::{Keep, Replace, Max, Min, Sum, Count}`。

`Cumulator::from_frame_in_budget(&fine, tf, spec, &mut budget)` 摄入初始 datetime 批次，并在调用方账本上预留驻留存储。`Cumulator::from_frame` 使用宿主机物理内存上限。两个构造器均接受带合法 DatetimeIndex 的空批次，用来保留初始 schema，等待首个周期。增量 `Cumulator::append` 要求非空输入。`into_frame` 返回独立的聚合结果，`into_parts` 还返回开放周期的细 bar 持有者，后者在调用方账本上保有驻留预留。 [Rust 累积接口](../../crates/volas/README.zh-CN.md#时间框架累积ohlcv-重采样)

Python 时间帧构造和折叠要求 DatetimeIndex。索引类型不匹配时抛出 `DTypeError`（是 `TypeError`）。

空的时间帧在派生及 pickle 往返后仍保留细 bar 的列序、dtype 和时间索引。首次追加按原始 schema 准入，例如源列为 `float32` 时，`count` 的显示列为 `int64`，追加值仍须满足 `float32` 的范围。

Rust 的 `LiveFrame::with_forming_bar(frame, forming, &mut budget)` 可以附加形成中的周期。`LiveFrame::append_rows` 会在同一事务内折叠细 bar，并更新显示 frame、缓存与预算。空批次种子尚无开放周期时，单独调用 `FormingBar::fold_bar` 会将首根粗 bar 作为 `FoldOutcome::Updated` 返回，其中 `replaced_last_fine` 为 `false`。`FormingBar::rollover` 也可以开启首个周期并返回首根粗 bar。
