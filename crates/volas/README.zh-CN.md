# volas

[English](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.md) | 简体中文

一个 Rust 驱动、OHLCV 形态的 `DataFrame`，面向 K 线 / 行情时间序列，内置技术指标 **directive（指令）** 引擎。

volas 刻意做窄——它不是通用 DataFrame，而是面向实时 OHLCV 流水线：通过指标的 *directive* 名字来计算它（`"ma:20"`、`"macd.signal"`、`"close > open"`），并把 bar 重采样 / 累积到更粗的时间框架。

```sh
cargo add volas
```

> PyPI 上还有一个同名的 Python 包 `volas`——同一套 Rust 内核，经 PyO3 暴露。参见 [volas Python 项目(GitHub)](https://github.com/kaelzhang/volas/blob/main/README.zh-CN.md) 与 [PyPI 上的 `volas`](https://pypi.org/project/volas/)。它与本 crate 是两个独立的发行物；两边的 directive 词汇完全一致。

## 快速上手

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse};

// 用具名列构造一个 frame（这里只有 `close`）。
let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
    None,
).unwrap();

// 用 directive 字符串计算指标。`ma:2` 是 2 周期 SMA。
let directive = parse("ma:2").unwrap();
let ma = execute(&df, &directive, Default::default()).unwrap();

assert!(!ma.is_valid(0));             // 预热行是 NA（尚无取值）
assert_eq!(ma.to_f64_vec().unwrap()[3], 3.5);  // (3.0 + 4.0) / 2
```

## 数据模型

`DataFrame` 是一组等长、具名、带类型的 `Column`，共享同一个行 `Index`。`Column` 是一段连续的类型化缓冲区；任意单元格都可以独立地为 `NA`（缺失），与其取值无关——参见下文 [缺失值(NA)](#缺失值na)。

```rust
use volas::{Column, DataFrame, DType};

let df = DataFrame::new(
    vec!["open".to_string(), "close".to_string()],
    vec![
        Column::f64(vec![10.0, 11.0, 12.0]),
        Column::f64(vec![10.5, 10.5, 13.0]),
    ],
    None, // None => 默认的 0..n RangeIndex
).unwrap();

assert_eq!(df.height(), 3);
assert_eq!(df.width(), 2);
assert_eq!(df.names(), &["open".to_string(), "close".to_string()]);

let close = df.column("close").unwrap();   // -> &Column
assert_eq!(close.dtype(), DType::F64);
assert_eq!(close.to_f64_vec().unwrap()[2], 13.0);    // 拥有所有权的 Vec<f64>
assert_eq!(close.as_f64(), Some(&[10.5, 10.5, 13.0][..])); // 借用切片（仅 F64）
```

列构造器：`Column::f64`、`Column::i64`、`Column::bool`、`Column::str`。取值用 `Column::to_f64_vec`（拥有所有权，按 `float64` 精确表示检查整数与 datetime 纪元纳秒值：`±2**53` 内均精确，范围外如 `2**60` 被接受、`2**53 + 1` 返回 `VolasError::PrecisionLoss`）、`Column::as_f64`（借用，非 `f64` 返回 `None`）、`Column::is_valid`（逐单元格 NA 检查）、`Column::len`、`Column::dtype`。

`IndexKind::IntRange` 是 volas 在选择行时可能产生的紧凑等步长整数索引。用 `RangeLabels::parts` 读取其参数，用 `IndexKind::Int64` 提供显式整数标签。

原点追踪与缓存指令位于 `volas::directive::LiveFrame`（也在顶层重导出为 `volas::LiveFrame`），`DataFrame` 保持纯列式表格。使用 `LiveFrame::new` 创建无界实时帧，或使用 `LiveFrame::bounded(frame, window, declared, options, budget)` 创建固定滚动窗口帧；通过 `LiveFrame::install_computed` 安装缓存指令列，通过 `LiveFrame::append_rows` 或 `LiveFrame::append_folded` 追加实时行，并通过 `LiveFrame::refresh_cached` 刷新过期缓存列。只读与派生访问通过 `frame`、`into_frame`、`data_frame`、`height`、`width`、`origin`、`logical_range`、`is_warmed`、`has_computed`、`is_computed`、`has_stale_computed`、`slice_rows` 和 `try_clone` 完成。

实时流式入口（`bounded`、`install_computed`、`append_rows`、`append_folded`、`refresh_cached`、`slice_rows`、`try_clone`）接收调用方的 `&mut MemoryBudget`，在每一步实时操作中统一执行内存上限；一次性构造和编辑操作则使用宿主机物理内存上限。开区间终点 `origin + height` 必须能由 `usize` 表示，带缓存指令的帧还要求 `origin + height <= 2^53`：`LiveFrame::append_rows` 与 `LiveFrame::append_folded` 若超出该上限会在发布任何行变更前返回 `VolasError::Overflow`，`LiveFrame::install_computed` 在 `origin + height` 超出 `2^53` 时同样返回 `VolasError::Overflow`。

```rust
use volas::{Column, DataFrame, IndicatorOptions, LiveFrame, MemoryBudget};
use volas::directive::parse;

let mut budget = MemoryBudget::unbounded();
let initial = DataFrame::new(
    vec!["close".into()],
    vec![Column::f64(vec![1.0, 2.0, 3.0])],
    None,
).unwrap();
let mut live = LiveFrame::new(initial).unwrap();
let ast = (*parse("ma:2").unwrap()).clone();
live.install_computed("ma:2", ast, IndicatorOptions::default(), &mut budget).unwrap();

let more = DataFrame::new(
    vec!["close".into()],
    vec![Column::f64(vec![4.0, 5.0])],
    None,
).unwrap();
live.append_rows(&more, &mut budget).unwrap();
assert!(live.has_stale_computed());
live.refresh_cached(None, &mut budget).unwrap();
assert!(!live.has_stale_computed());

let ma = live.frame().column("ma:2").unwrap().to_f64_vec().unwrap();
assert_eq!(ma[4], 4.5); // (4.0 + 5.0) / 2
```

`DataFrame::series(name)` 和 `series_at(position)` 将 Frame 已接纳的形状传给 Series；`series_rows(name, start, end)` 直接提取最终夹取的行范围，不先克隆完整索引。`series_at` 对越界列位置会像索引 `columns()` 一样 panic；任意独立 parts 仍使用受检的 `Series::new`。

`Column` 的存储配对及 `Series` 的结构均不公开；通过列的只读类型访问器或借用的 `ColumnView` 读取数据。`Series::new` 在所有构建模式下检查数据与索引的长度，使用 `name()`、`data()` 和 `index()` 借用各部分；受检的 `Series::scatter` 仅更新选中的值，保持结构和标签不变。

带标签的索引统一使用 `Index::new(name, IndexKind::...)` 构造：datetime 标签必须严格递增且不含 NaT，整数和字符串标签必须唯一但不限制顺序。`DataFrame::new` 也验证索引；`Index::take`、`extend` 及 frame 行选择若产生无效标签则返回错误，因此 datetime 索引不能逆序排列。


Rust 写入会在发布前检查完整选择：`Column::scatter` 检查位置和值数量，`DataFrame::append` 在提交前检查 schema、值和一份索引接纳计划。实时累积与未闭合形成柱由 `volas::time::FormingBar`（`fold_bar` / `rollover` / `refold`）统一封装，内部折叠布局与开盘周期辅助均为 crate 私有；带缓存指令执行与有界窗口状态由 `volas::directive::LiveFrame` 承担，`DataFrame` 保持纯列式表格。`Series::from_column` 和 `DataFrame::from_columns` 根据接纳的形状构建受检位置索引；NumPy 与 DLPack 导出由 Column owner 完成一次类型分派。DLPack tensor、shape 和 keepalive 共用一份分配；Series factory 继承物理列存储的长度可表示性，任意独立位置长度仍需受检。

分组归约通过 `RowGroups::reduce` 执行，操作参数为 `volas::CombineOp`。底层折叠提交路径均为私有。

Rust 归约接纳保存不可变位置切片或拥有型 Range，不能依赖任意 Clone 迭代器。`RowGroups::new` / `from_offsets` 一次验证分组数量、非空及每个位置；不可变凭证经 `groups.reduce(&column, op)` / `groups.reduce_with_spare(&column, op, spare_rows, spare_bytes)` 可供同一已接纳源高度的各列复用。密集选择复用输入有限性事实，稀疏选择不会扫描整列。

### 缺失值(NA)

所有 dtype 均用有效性位图记录缺失，全有效列无需分配位图。浮点 NaN 和正负无穷可以是有效值。用 `is_valid` 检查单元格，用 `null_count` 统计缺失。`Column::f64_with` 和 `Column::datetime_with` 接收载荷与同长度的 `Validity`。日期构造返回 `Result`，拒绝超出范围的有效值。

底层缺失占位增长仅供已接纳的 frame 写入内部使用；公开列扩展经 `Column::append` 追加同 dtype 的缺失列。

```rust
use volas::Column;
use volas::Validity;

let mask = Validity::from_valid_iter(3, [true, false, true]).unwrap();
let prices = Column::f64_with(vec![1.0, 0.0, f64::NAN], mask).unwrap();
assert_eq!(prices.null_count(), 1);
assert!(prices.is_valid(0));
assert!(!prices.is_valid(1));
assert!(prices.is_valid(2) && prices.get_f64(2).is_nan());

// 所有列 dtype 均使用有效性掩码；`from_options` 可直接构造带缺失位的列。
let volume = Column::i64_from_options([Some(100), None, Some(300)]); // 第 1 格是 NA
assert_eq!(volume.null_count(), 1);
assert!(!volume.is_valid(1));

// 显式掩码必须恰好覆盖全部取值，否则是形状错误。
let checked = Column::i64_with(vec![100, 0, 300], Validity::from_valid_iter(3, [true, false, true]).unwrap());
assert_eq!(checked.unwrap(), volume);
assert!(Column::i64_with(vec![1], Validity::from_valid_iter(3, [true, false, true]).unwrap()).is_err());
```

在所有构建模式下，`Column::is_valid` 收到越界下标都会触发 panic。`Validity::is_valid` 会检查实际位图的长度。独立的全有效掩码没有长度，读取对应列时才会检查行下标。

指标的预热行也是 NA——例如 2 周期 SMA 在头部有一个 NA 行：

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse};

let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.0, 2.0, 3.0])],
    None,
).unwrap();
let ma = execute(&df, &parse("ma:2").unwrap(), Default::default()).unwrap();

assert!(!ma.is_valid(0));        // 预热行是 NA
assert_eq!(ma.null_count(), 1);
```

## 通过 directive 计算指标

directive 引擎是计算指标的主要方式：用 `parse` 把 directive 字符串解析成 `Ast`，再用 `execute` 在 `DataFrame` 上执行得到一个 `Column`。它**统一**覆盖所有内置指标——完整的 directive 参考见 [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md)。

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse, stringify};

let n = 40;
let df = DataFrame::new(
    vec!["open".to_string(), "close".to_string()],
    vec![
        Column::f64((1..=n).map(|x| x as f64).collect()),
        Column::f64((1..=n).map(|x| x as f64 + 0.5).collect()),
    ],
    None,
).unwrap();

// 单输出 directive -> 一个 Column。
let rsi = execute(&df, &parse("rsi:14").unwrap(), Default::default()).unwrap();
assert_eq!(rsi.len(), 40);

// 多输出指标：用 sub-command 取它的每一条线。
let macd   = execute(&df, &parse("macd").unwrap(), Default::default()).unwrap();
let signal = execute(&df, &parse("macd.signal").unwrap(), Default::default()).unwrap();
let hist   = execute(&df, &parse("macd.histogram").unwrap(), Default::default()).unwrap();
assert_eq!((macd.len(), signal.len(), hist.len()), (40, 40, 40));

// 比较类 directive -> Bool 列（可用作行掩码）。
let bullish = execute(&df, &parse("close > open").unwrap(), Default::default()).unwrap();
assert_eq!(bullish.len(), 40);

// `@` 后缀指定输入列；规范形式会省略默认输入。
let ast = parse("ma:20@close").unwrap();
assert_eq!(stringify(&*ast), "ma:20");
```

directive 的形态是 `name:arg0,arg1,...@col0,col1,...`——`name` 是指标，`:` 后是它的参数，`@` 后是输入列（各有合理默认，例如 `close`）。多输出指标把每条线暴露为 `name.subcommand`（`macd.signal`、`boll.upper`、`kdj.k`）。所有 directive 的确切参数、默认值与 sub-command 见 [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md)。

`volas::directive::parse` 返回经过校验、不可变更内部表示的 `volas::directive::Ast`。`execute`、`lookback` 与 `stringify` 都接受 `&Ast`。`Render` 是 `stringify` 使用的密封输入 trait。

无需执行指令即可获得其回看行数。有界帧用它来确定应保留的历史余量。对输入完整的 20 周期 SMA，回看行数恰好也是 19 行预热期。默认 KDJ 的回看行数为 27，但从第一根 bar 起就可以产出值。

```rust
use volas::directive::{lookback, parse};

let ast = parse("ma:20").unwrap();
assert_eq!(lookback(&ast), 19); // 20 周期 SMA 有 19 个预热行
```

### 指标选项

directive 引擎分别读取有效位与载荷。`volas::IndicatorOptions` 指定有效 `NaN` 的处理方式（`NanPolicy`：`Propagate`、`Omit`、`Raise`）以及缺失行是否推进 `Clock`（`Observations` 或 `Positions`）。在 `Clock::Observations` 下，缺失行不改变递推状态。正负无穷作为有效值参与计算。参见 [缺失与非有限输入](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#missing-and-non-finite-inputs)。

## 通用滚动与 EWM 窗口

`volas::compute::window` 提供基于行位置的滚动、扩展（`window = usize::MAX`）和指数加权（EWM）列统计：

- **类型化请求**：`WindowRequest::Trailing`（配合 `WindowMetric` 与 `ReductionOptions`）以及 `WindowRequest::Ewm`（配合 `EwmMetric`、`Clock` 与 `NanPolicy`）。通过 `WindowRequest::run`（或 `run_from`）在单列上执行，或通过 `WindowRequest::run_frame` 在整个 `DataFrame` 上执行。
- **便捷函数**：`count`、`sum`、`mean`、`min`、`max`、`median`、`mode`、`var`、`std`、`sem`、`dev`、`skew`、`kurt`、`nunique`、`quantile`、`rank`、`cov`、`corr`、`ewm_sum`、`ewm_mean`、`ewm_var`、`ewm_std`、`ewm_cov`、`ewm_corr`。
- **参数校验**：`validate_window`、`validate_alpha`、`validate_quantile` 与 `validate_rank` 可独立于数据校验参数。非法参数（如 `window == 0`、`min_periods > window`、`alpha` 超出 `(0, 1]`、`q` 超出 `[0, 1]`、不支持的 `RankMethod` 或配对列长度不一致）会在读取任何行前被拒绝，并以 `Err(VolasError::Value(_))` 返回。

```rust
use volas::compute::window::{self, ObsCount, RowSpan, WindowMetric, WindowRequest, WindowSpan};
use volas::{Column, MemoryBudget, ReductionOptions, VolasError};

let values = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
let mut budget = MemoryBudget::unbounded();

// 便捷函数：2 行向后滚动均值。
let avg = window::mean(&values, 2, 2, ReductionOptions::default(), &mut budget).unwrap();
assert!(!avg.is_valid(0));
assert_eq!(avg.to_f64_vec().unwrap()[3], 3.5);

// 等价的类型化 WindowRequest（支持居中窗口与 run_frame）。
let req = WindowRequest::Trailing {
    span: WindowSpan::Fixed(RowSpan(2)),
    min_periods: ObsCount(2),
    center: false,
    metric: WindowMetric::Mean,
    options: ReductionOptions::default(),
};
let via_req = req.run(&values, None, &mut budget).unwrap();
assert_eq!(via_req.validity_mask(true).unwrap(), avg.validity_mask(true).unwrap());
assert_eq!(&via_req.to_f64_vec().unwrap()[1..], &avg.to_f64_vec().unwrap()[1..]);

// 非法参数在读取数据前即返回 VolasError::Value。
let err = window::mean(&values, 0, 1, ReductionOptions::default(), &mut budget).unwrap_err();
assert!(matches!(err, VolasError::Value(_)));
```

## 内存预算

接受 `&mut volas::MemoryBudget` 的接口（如 `volas::compute::window` 函数、`volas::LiveFrame`、`volas::time::FormingBar` 与 `volas::time::Cumulator` 流式入口）会检查预算覆盖的分配，超出上限前返回 `VolasError::Memory`。

- `MemoryBudget::unbounded()`——零分配的宿主机物理内存上限（不创建账本）；
- `MemoryBudget::tracked()`——以宿主机物理内存为上限并启用实时记账（通过对应的 `BudgetLedgerHandle` 查看已提交与峰值字节）；
- `MemoryBudget::with_cap(max_bytes: u64)`——将上限设为 `min(max_bytes, host_memory)`（不会超过宿主机物理内存）；
- `BudgetLedgerHandle`——`MemoryBudget` 不实现 `Clone`；可通过 `BudgetLedgerHandle::with_cap(max_bytes)`、`BudgetLedgerHandle::tracked()` 或 `budget.shared_handle()` 构造并在跨线程或并发事务间共享账本，再调用 `handle.open_budget()`；
- `handle.limit()`、`handle.committed()`、`handle.report()` 与 `handle.reset_peak()`——通过 `BudgetLedgerHandle` 查看生效上限、当前已提交字节数与峰值/拒绝统计（`MemoryReport`），或重置记录的峰值。

在流式会话（`LiveFrame`、`FormingBar`、`Cumulator`）中，驻留字节按数据和状态缓冲区的已分配容量计量，包括列、索引和续算缓冲区的备用容量。`handle.committed()` 记录绑定到该账本的存活对象所持有的缓冲区容量。每个对象有自己的预留额度，包括由 `try_clone`、`slice_rows`、`bounded` 和 `Cumulator::into_parts` 派生的对象。写时复制共享缓冲区按每个持有者的完整容量保守计费。头部压缩或周期切换释放的容量会降低 `handle.committed()` 并重新在上限内可用，对象析构时会退回其全部预留额度。

每个对象的固定元数据，例如指令语法树、名称表和缓存列描述，均在预留范围之外。总堆占用包含这部分分配，因此可能超过预算上限。

返回给调用方的快照（`Cumulator::frame`、`Cumulator::last`、`Cumulator::into_frame` 与产出的 `FormingBar` 行）在所传入的预算上保留其驻留额度，直至该存储的最后一个视图被释放；同一账本上的共享容量只计一次。预留额度在发布状态变更前完成准入，因此包括 `LiveFrame::refresh_cached(None, budget)` 在内的任何操作失败时，对象与 `handle.committed()` 均保持不变。

```rust
use volas::BudgetLedgerHandle;

let handle = BudgetLedgerHandle::with_cap(64 * 1024 * 1024);
let _budget = handle.open_budget();
assert!(handle.limit() <= 64 * 1024 * 1024);
assert_eq!(handle.committed(), 0);
let report = handle.report();
assert_eq!(report.limit_bytes, handle.limit());
assert_eq!(report.committed_bytes, 0);
assert_eq!(report.peak_committed_bytes, 0);
assert_eq!(report.refusal_count, 0);
```

一次性构造与编辑方法（例如 `DataFrame::append`、`Column::append`、`Index::new` 和 `scatter`）按宿主机物理内存上限检查预算覆盖的分配。接收调用方预算的流式方法使用该预算的上限。

## 读写 CSV

```rust,no_run
use volas::{read_csv, ReadCsvOptions};

// 默认：逗号分隔、首行为表头、标准 NA token。
let df = read_csv("ohlcv.csv", &ReadCsvOptions::default()).unwrap();
println!("{} rows x {} cols", df.height(), df.width());
```

`path` 接受任意 `AsRef<Path>`（`&str`、`String`、`PathBuf`）。通过 `ReadCsvOptions`（`delimiter`、`has_header`、`na_values`、`keep_default_na`、`nan_to_na`）调整解析。空字段始终读成缺失。默认启用内置缺失标记，`na_values` 可添加精确匹配的标记。写出自定义 `na_rep` 时，请将它配置为读取端启用的缺失标记，才能读回 NA。默认保留有效 NaN。

`read_csv` 使用从零开始的位置索引。写入端默认 `index: true`，将索引写为 CSV 的第一列。读取时这一列会作为普通数据推断类型。要恢复原标签，可根据字段重建 `Index` 后交给 `DataFrame::new`，按需解析 datetime 标签并恢复时区。只需数据列时，写入端可设置 `index: false`。

写入 CSV 可使用 `volas::write_csv`（流式写入任意 `std::io::Write`）或 `volas::write_csv_path`（写入文件），通过 `volas::WriteCsvOptions` 与 `volas::FloatFormat` 配置格式：

```rust
use volas::{write_csv, Column, DataFrame, FloatFormat, WriteCsvOptions};

let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.25, 2.5])],
    None,
).unwrap();
let opts = WriteCsvOptions {
    float_format: Some(FloatFormat::parse("%.2f").unwrap()),
    index: false,
    ..WriteCsvOptions::default()
};
let mut buf = Vec::new();
write_csv(&df, &mut buf, &opts).unwrap();
assert_eq!(String::from_utf8(buf).unwrap(), "close\n1.25\n2.50\n");
```

## 时间框架累积（OHLCV 重采样）

把更细的 bar 聚合到更粗的 `TimeFrame`（源必须带 `DatetimeIndex`）。默认 OHLCV 规则：`open`=first、`high`=max、`low`=min、`close`=last、`volume`=sum。

四根 1 分钟 OHLCV bar 聚合成两根 5 分钟 bar，标签为 1970-01-01 UTC 的周期起点 `00:00` 和 `00:05`。流式构造请使用 `Cumulator::from_frame_in_budget(fine: &DataFrame, tf: TimeFrame, spec: AggSpec, budget: &mut MemoryBudget) -> Result<Self>`。它摄入初始批次，并在调用方账本上预留驻留存储。一次性入口（`Cumulator::from_frame(&fine, tf, spec)`、`cumulate`、`aggregate_period`）使用宿主机物理内存上限。两个构造器都为消费式输出和首次实时追加预留容量。合法的空 datetime 批次会保留 schema，等待首个周期。`append` 要求非空批次。开放周期的聚合错误可延迟到读取结果或结束该周期时报告。

Python 的 `DataFrame(data, time_frame=...)` 按传入值显示预聚合行。折叠新行或重发的观测行时会应用聚合选项。参见[累积说明](https://github.com/kaelzhang/volas/blob/main/docs/zh-CN/cumulation.md)。

```rust
use volas::{Column, DataFrame, Index, IndexKind, MemoryBudget, TimeFrame, Tz};
use volas::time::{cumulate, AggSpec, Cumulator};

let index = Index::new(
    Some("time".into()),
    IndexKind::Datetime(vec![0, 60_000_000_000, 300_000_000_000, 360_000_000_000].into(), Tz::Utc),
).unwrap();
let fine = DataFrame::new(
    vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
    vec![
        Column::f64(vec![10.0, 11.0, 20.0, 21.0]),
        Column::f64(vec![12.0, 15.0, 24.0, 23.0]),
        Column::f64(vec![9.0, 8.0, 19.0, 18.0]),
        Column::f64(vec![11.0, 14.0, 22.0, 21.0]),
        Column::f64(vec![2.0, 3.0, 5.0, 7.0]),
    ],
    Some(index),
).unwrap();

let spec = AggSpec::ohlcv();
let batch = cumulate(&fine, TimeFrame::Min5, &spec).unwrap();
let mut budget = MemoryBudget::with_cap(1 << 20);
let live = Cumulator::from_frame_in_budget(&fine, TimeFrame::Min5, spec, &mut budget).unwrap();
let streamed = live.into_frame(&mut budget).unwrap();

for bars in [batch, streamed] {
    let IndexKind::Datetime(labels, Tz::Utc) = bars.index().kind() else {
        panic!("expected a UTC DatetimeIndex");
    };
    assert_eq!(labels.as_slice(), &[0, 300_000_000_000]);
    assert_eq!(bars.column("open").unwrap().as_f64().unwrap(), &[10.0, 20.0]);
    assert_eq!(bars.column("high").unwrap().as_f64().unwrap(), &[15.0, 24.0]);
    assert_eq!(bars.column("low").unwrap().as_f64().unwrap(), &[8.0, 18.0]);
    assert_eq!(bars.column("close").unwrap().as_f64().unwrap(), &[14.0, 21.0]);
    assert_eq!(bars.column("volume").unwrap().as_f64().unwrap(), &[5.0, 12.0]);
}
```

`TimeFrame` 是一个枚举（`Min1`、`Min5`、`Hour1`、`Day1` …），也可用 `TimeFrame::from_label("5m")` 从标签解析。

Rust 增量输入可用 `volas::time::Cumulator::append(&mut self, fine, &mut budget)`，开放周期的细粒度 bar 由 `volas::time::FormingBar`（`fold_bar` / `rollover` / `refold` / `try_clone`）维护。同族流式入口 `frame(&self, &mut budget)`、`last(&self, &mut budget)`、`into_parts(self, &mut budget)` 与 `into_frame(self, &mut budget)` 同样接收调用方的 `&mut MemoryBudget`。`frame` 返回独立快照，cumulator 仍可继续使用。`into_frame` 消费 cumulator 并返回独立的 frame。`into_parts` 还返回开放周期的 `FormingBar`，并在传入的预算上保有该对象的驻留预留。

空 datetime 批次作为种子时，`FormingBar::fold_bar` 将首根粗 bar 作为 `FoldOutcome::Updated` 返回，其中 `replaced_last_fine` 为 `false`。`FormingBar::rollover` 也可以开启首个周期并返回首根粗 bar。

`Column::reduce_selection` 拒绝越界位置。空选择默认返回 `NA`，`CombineOp::Count` 返回 `0`，`CombineOp::Sum` 在 `min_count=0` 时也返回 `0`。`time::aggregate_period` 要求同一周期内非空、严格递增且不含 NaT 的 datetime bar。普通 `Index` 与 `DataFrame` 构造始终要求标签唯一。

## 错误处理

可失败的函数返回 `Result<_, VolasError>`（单一错误枚举；`RowGroups` 操作返回 `Result<_, (usize, VolasError)>`，附带失败分组索引）——对非法输入不 panic。格式错误或显式写出的未知命令在 `parse` 处报错。单独的名称在执行时根据 frame 解析为列或命令。

```rust
use volas::directive::{parse, DirectiveError};

let ok = parse("ma:2");
assert!(ok.is_ok());

assert!(matches!(parse("definitely_not_an_indicator:5"), Err(DirectiveError::Directive(_))));
assert!(matches!(parse("ma:)"), Err(DirectiveError::Parse(_))));
```

## crate 结构

- 顶层——数据模型（`DataFrame`、`Series`、`Column`、`Index`、`RangeLabels`、`DType`、`Element`、`Scalar`、`Tz`、`ZoneRules`、`Validity`、`RowGroups`、`CombineOp`、`MemoryBudget`、`BudgetLedgerHandle`、`MemoryReport`、`IndicatorOptions`、`Clock`、`NanPolicy`、`ReductionOptions`、`LiveFrame`、`Result`、`VolasError`、`IoFailure`）、CSV 读写（`read_csv`、`ReadCsvOptions`、`write_csv`、`write_csv_path`、`WriteCsvOptions`、`FloatFormat`）以及 `TimeFrame`；
- `directive`——`parse` / `execute` / `stringify` / `lookback`、`Ast`、`Render`、`LiveFrame` 与 `ServiceError`；
- `compute::window`——基于行位置的滚动、扩展与 EWM 窗口统计（`WindowRequest`、`WindowMetric`、`EwmMetric`、窗口函数与参数校验器）；
- `time`——时间框架累积（`cumulate`、`aggregate_period`、`Cumulator`、`FormingBar`、`CombineOp`、`AggSpec`、`TimeFrame`、`Span`、`FoldOutcome`、`TimeError`）。

本 crate 是 volas 工作区唯一的公开用户入口，通过单一依赖提供受检接口。内部子 crate 与 `#[doc(hidden)]` 项不属于公开文档 API。

## 许可证

[MIT](https://github.com/kaelzhang/volas/blob/main/LICENSE)
