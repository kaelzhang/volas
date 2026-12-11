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

原点追踪与缓存指令位于 `volas::directive::LiveFrame`（也在顶层重导出为 `volas::LiveFrame`），`DataFrame` 保持纯列式表格。开区间终点 `origin + height` 必须能由 `usize` 表示，带缓存指令的帧还要求 `origin + height <= 2^53`。通过 `LiveFrame::append_rows` 或 `LiveFrame::append_folded` 追加行时，若超出该上限会在发布任何行变更前返回 `VolasError::Overflow`。通过 `LiveFrame::with_continuation` 恢复非零原点或延续历史必须在尚未缓存指令、原点为 0 且未保留前导历史的帧上进行（否则返回 `VolasError::Value`）。`LiveFrame::install_computed` 与 `LiveFrame::set_computed` 在 `origin + height` 超出 `2^53` 时返回 `VolasError::Overflow`。

`DataFrame::series(name)` 和 `series_at(position)` 将 Frame 已接纳的形状传给 Series；`series_rows(name, start, end)` 直接提取最终夹取的行范围，不先克隆完整索引。`series_at` 对越界列位置会像索引 `columns()` 一样 panic；任意独立 parts 仍使用受检的 `Series::new`。

`Column` 的存储配对及 `Series` 的结构均不公开；通过列的只读类型访问器或借用的 `ColumnView` 读取数据。`Series::new` 在所有构建模式下检查数据与索引的长度，使用 `name()`、`data()` 和 `index()` 借用各部分；受检的 `Series::scatter` 仅更新选中的值，保持结构和标签不变。

带标签的索引统一使用 `Index::new(name, IndexKind::...)` 构造：datetime 标签必须严格递增且不含 NaT，整数和字符串标签必须唯一但不限制顺序。`DataFrame::new` 也验证索引；`Index::take`、`extend` 及 frame 行选择若产生无效标签则返回错误，因此 datetime 索引不能逆序排列。


Rust 写入会在发布前检查完整选择：`Column::scatter` 检查位置和值数量，`DataFrame::append` 在提交前检查 schema、值和一份索引接纳计划。实时累积与未闭合形成柱由 `volas::time::FormingBar`（`fold_bar` / `rollover` / `refold`）统一封装，内部折叠布局与开盘周期辅助均为 crate 私有；带缓存指令执行与有界窗口状态由 `volas::directive::LiveFrame` 承担，`DataFrame` 保持纯列式表格。`Series::from_column` 和 `DataFrame::from_columns` 根据接纳的形状构建受检位置索引；NumPy 与 DLPack 导出由 Column owner 完成一次类型分派。DLPack tensor、shape 和 keepalive 共用一份分配；Series factory 继承物理列存储的长度可表示性，任意独立位置长度仍需受检。

单元格折叠由 `Column::check_fold` 校验，操作参数为 `volas_core::CombineOp`（例如由 `volas::time::Agg::as_combine_op` 获得）；分组归约通过 `RowGroups::reduce` 执行。底层折叠提交路径均为私有。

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

在所有构建模式下，`Column::is_valid` 和 `volas_core::Bitmap::get` 收到越界下标都会触发 panic。`Validity::is_valid` 会检查实际位图的长度。独立的全有效掩码没有长度，读取对应列时才会检查行下标。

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

Rust 调用方通过 `volas::directive::parse` 或 `volas_directive::bind_frame` 获得经过校验、不可变更内部表示的 `volas::directive::Ast`。通过 `node()` 与 `continuation()` 查看它；命令参数提供只读的 `values()`、`spec()` 与 `bare()` 访问器。执行、lookback 与续算 API 都接受 `&Ast`。binder 在绑定时一次性准备续算计划，包括其中的有状态子树及其隐藏输入列。`stringify` 接受 `&Ast` 或宽松的 `&volas_directive::types::Form`，使用同一个规范渲染器。

预热长度（出现第一个有效值之前的行数）无需计算即可获得：

```rust
use volas::directive::{lookback, parse};

let ast = parse("ma:20").unwrap();
assert_eq!(lookback(&ast), 19); // 20 周期 SMA 有 19 个预热行
```

### 列计算内核

directive 和 `compute` 的列入口分别读取有效位与载荷。`IndicatorOptions` 指定有效 NaN 的处理方式与时钟。观测时钟跳过缺失行，位置时钟按经过的行推进。正负无穷作为有效值参与计算。
[缺失与非有限输入](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#missing-and-non-finite-inputs)

窗口调用与参数错误示例见 [compute crate 指南](https://github.com/kaelzhang/volas/blob/main/crates/volas-compute/README.md)。

## 读取 CSV

```rust,no_run
use volas::{read_csv, ReadCsvOptions};

// 默认：逗号分隔、首行为表头、标准 NA token。
let df = read_csv("ohlcv.csv", &ReadCsvOptions::default()).unwrap();
println!("{} rows x {} cols", df.height(), df.width());
```

`path` 接受任意 `AsRef<Path>`（`&str`、`String`、`PathBuf`）。通过 `ReadCsvOptions`（`delimiter`、`has_header`、`na_values`、`keep_default_na`、`nan_to_na`）调整解析。默认保留有效 NaN。

## 时间框架累积（OHLCV 重采样）

把更细的 bar 聚合到更粗的 `TimeFrame`（源必须带 `DatetimeIndex`）。默认 OHLCV 规则：`open`=first、`high`=max、`low`=min、`close`=last、`volume`=sum。

```rust,no_run
use volas::{Column, DataFrame, TimeFrame};
use volas::time::{cumulate, AggSpec};

// 实际中 `df` 带 1 分钟 DatetimeIndex;这里用一个占位 frame。
let df = DataFrame::new(vec!["close".to_string()], vec![Column::f64(vec![1.0])], None).unwrap();

// 重采样到 5 分钟 bar。
let five_min = cumulate(&df, TimeFrame::Min5, &AggSpec::ohlcv()).unwrap();
let _ = five_min;
```

`TimeFrame` 是一个枚举（`Min1`、`Min5`、`Hour1`、`Day1` …），也可用 `TimeFrame::from_label("5m")` 从标签解析。

Rust 增量输入可用 `volas::time::Cumulator::append`，开放周期的细粒度 bar 由 `volas::time::FormingBar`（`fold_bar` / `rollover` / `refold`）维护。`frame(&self)` 返回独立快照，cumulator 仍可继续使用；完成输入后，`into_frame(self)` 消费 cumulator 并转移输出 buffer。

`Cumulator::from_frame(&fine, tf, spec)` 构建并摄入初始批次，为消费式输出和首次实时追加预留容量；验证行为与 `new` 后调用 `append` 一致，仍延迟检查未闭合周期的错误。普通 `new` / `append` 构建器保留既有快照容量预算。

`time::Agg::reduce` 拒绝空选择或越界选择。`time::aggregate_period` 要求同一周期内非空、严格递增且不含 NaT 的 datetime bar；普通 `Index` 与 `DataFrame` 构造始终要求标签唯一。

## 错误处理

可失败的函数返回 `Result<_, VolasError>`（单一错误枚举）——对非法输入不 panic。未知或格式错误的 directive 在 `parse` 处报错：

```rust
use volas::VolasError;
use volas::directive::parse;

let ok = parse("ma:2");
assert!(ok.is_ok());

let bad: Result<_, VolasError> = parse("definitely_not_an_indicator:5");
assert!(bad.is_err());
```

## crate 结构

- 顶层——数据模型（`DataFrame`、`Series`、`Column`、`Index`、`DType`、`Scalar`、`Tz`、`Result`、`VolasError`），以及 `read_csv` 和 `TimeFrame`；
- `directive`——`parse` / `execute` / `stringify` / `lookback`，以及 `Ast`；
- `compute`——数值内核与技术指标（纯函数）；
- `time`——时间框架累积（OHLCV 重采样）；


本 crate 通过单一依赖提供经过选择的受检接口，不再重导出完整 core 或其底层存储类型。

## 许可证

[MIT](https://github.com/kaelzhang/volas/blob/main/LICENSE)
