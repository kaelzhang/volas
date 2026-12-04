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
let ma = execute(&df, &directive).unwrap();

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

列构造器：`Column::f64`、`Column::i64`、`Column::bool`、`Column::str`。取值用 `Column::to_f64_vec`（拥有所有权，检查 float64 整数范围）、`Column::as_f64`（借用，非 `f64` 返回 `None`）、`Column::is_valid`（逐单元格 NA 检查）、`Column::len`、`Column::dtype`。

缓存指令的 DataFrame 要求 `origin + height <= 2^53`。`DataFrame::set_computed` 和 `DataFrame::set_computed_column` 会在超出该范围时返回 `VolasError::Overflow`。请在缓存指令或保留前导历史前调用 `DataFrame::with_origin` 设置原点。已有任一种历史的帧更改原点会返回 `VolasError::Value`。

`DataFrame::series(name)` 和 `series_at(position)` 将 Frame 已接纳的形状传给 Series；`series_rows(name, start, end)` 直接提取最终夹取的行范围，不先克隆完整索引。`series_at` 对越界列位置会像索引 `columns()` 一样 panic；任意独立 parts 仍使用受检的 `Series::new`。

`Column` 的存储配对及 `Series` 的结构均不公开；通过列的只读类型访问器或借用的 `ColumnView` 读取数据。`Series::new` 在所有构建模式下检查数据与索引的长度，使用 `name()`、`data()` 和 `index()` 借用各部分；受检的 `Series::scatter` 仅更新选中的值，保持结构和标签不变。

带标签的索引统一使用 `Index::new(name, IndexKind::...)` 构造：datetime 标签必须严格递增且不含 NaT，整数和字符串标签必须唯一但不限制顺序。`DataFrame::new` 也验证索引；`Index::take`、`extend` 及 frame 行选择若产生无效标签则返回错误，因此 datetime 索引不能逆序排列。


Rust 写入会在发布前检查完整选择：`Column::scatter` 检查位置和值数量，`DataFrame::append` 在提交前检查 schema、值和一份索引接纳计划；`OpenPeriod::push` 复用相同的受检追加。已聚合行通过 `check_folded_row(...).land()` 发布，原始追加及聚合提交 helper 为私有。`Series::from_column` 和 `DataFrame::from_columns` 根据接纳的形状构建受检位置索引；NumPy 与 DLPack 导出由 Column owner 完成一次类型分派。

组合式实时 fold 使用不可伪造的 `volas_core::FoldLayout`、`volas_core::AdmittedBars`、`volas_time::TimedBar` 与 `volas_time::OpenBar` 凭证：schema、位置与浮点 fold 不失败的结论接纳一次，周期 key 计算一次，下游消费凭证；schema 变更使旧计划失效，独立受检写入口保留。单条替换消费不增长索引的凭证，Range 延长仅执行一次常数时间受检步骤。DLPack tensor、shape 和 keepalive 共用一份分配；Series factory 继承物理列存储的长度可表示性，任意独立位置长度仍需受检；源缓存列若属于目标的数据列，会按普通值接纳，源计算身份与历史不会进入 open period。

单元格 fold 经 `Column::check_fold_cell` / `check_reduced_cell` 接纳，操作参数为 `volas_core::CombineOp`（可由 `volas::time::Agg::as_combine_op` 获得）。已有目标的完整归约经 `check_reduction` 接纳；返回的凭证绑定原目标，通过 `land()` 完成检查和提交，原始 fold 提交方法为私有。运行中聚合对象经 `check_push(bar, resent).land()` 接纳单条 fine bar，并检查 schema、周期与重发时间；`check_restart(bar, &spec)` 只归约一次新周期首条 bar，可先追加其 `current()`，再以 `land()` 发布 restart。

Rust 归约接纳保存不可变位置切片或拥有型 Range，不能依赖任意 Clone 迭代器。`RowGroups::new` / `from_offsets` 一次验证分组数量、非空及每个位置；不可变凭证经 `groups.reduce(&column, op)` / `groups.reduce_with_spare(&column, op, spare_rows, spare_bytes)` 可供同一已接纳源高度的各列复用。密集选择复用输入有限性事实，稀疏选择不会扫描整列。

`DataFrame::set_computed_column` 一次安装列值和 computed 身份；`volas_core::FoldLayout::admit_cached` 一次选择并接纳缓存 schema，`volas_core::AdmittedBar::prepare_append_cached` / `prepare_checkpoint` 返回持有目标独占借用的提交计划。列值缓冲区和 validity 的增长容量先准备完毕，随后才发布索引、替换值和缓存游标。

`DataFrame::set_computed` 只标记已有列，传入未知列名时保持 frame 原样。通过 `with_continuation` 恢复计算列身份会使旧的 fold 布局失效。`check_forming_fold`、`check_refold` 和 `refold_forming_row` 要求目标为最后一行。`PeriodAggregate::restart_bar` 要求沿用当前聚合器的列名、列顺序、dtype 和聚合操作。

### 缺失值(NA)

单元格的缺失与其取值无关。浮点列用 `NaN` 作为 NA 标记；整数 / 布尔 / 字符串列携带一个显式的有效性掩码（validity mask）。可以用可选单元格构造（`Column::i64_from_options` / `bool_from_options` / `str_from_options`），也可以用取值加掩码经受检的 `Column::i64_with` / `i32_with` / `bool_with` / `str_with` 构造（掩码长度不符是错误）。用 `is_valid` 逐单元格检查缺失，用 `null_count` 计数。

底层缺失占位增长仅供已接纳的 frame 写入内部使用；公开列扩展经 `Column::append` 追加同 dtype 的缺失列。

```rust
use volas::Column;
use volas::Validity;

// 浮点列：NaN 即缺失标记。
let prices = Column::f64(vec![1.0, f64::NAN, 3.0]);
assert_eq!(prices.null_count(), 1);
assert!(prices.is_valid(0));
assert!(!prices.is_valid(1));         // 第 1 格是 NA
assert!(prices.get_f64(1).is_nan());  // 读取 NA 的 f64 得到 NaN

// 整数 / 布尔 / 字符串列用有效性掩码，而非哨兵值。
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
let ma = execute(&df, &parse("ma:2").unwrap()).unwrap();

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
let rsi = execute(&df, &parse("rsi:14").unwrap()).unwrap();
assert_eq!(rsi.len(), 40);

// 多输出指标：用 sub-command 取它的每一条线。
let macd   = execute(&df, &parse("macd").unwrap()).unwrap();
let signal = execute(&df, &parse("macd.signal").unwrap()).unwrap();
let hist   = execute(&df, &parse("macd.histogram").unwrap()).unwrap();
assert_eq!((macd.len(), signal.len(), hist.len()), (40, 40, 40));

// 比较类 directive -> Bool 列（可用作行掩码）。
let bullish = execute(&df, &parse("close > open").unwrap()).unwrap();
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

### 原始 kernel（进阶）

directive 引擎是推荐的 API。若想不经 `DataFrame` 直接调用，`compute` 模块以对 slice 的纯函数（`&[f64] -> Vec<f64>`）暴露这些数值内核；多数用户应优先用 directive——它稳定、完整，且与 Python 侧完全一致。这些内核遵循与 directive 引擎相同的缺失行规则：递归指标的任一输入在某行为 NaN 时，该行输出 NaN，递归从上一个完整行继续，如同该行不存在（见 [缺失与非有限输入](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#missing-and-non-finite-inputs)）。

Rust `compute::window` 辅助函数在窗口、衰减、分位数、排名或输入形状参数无效时返回类型化的 `WindowError`，见 [compute crate 指南](https://github.com/kaelzhang/volas/blob/main/crates/volas-compute/README.md)。

## 读取 CSV

```rust,no_run
use volas::{read_csv, ReadCsvOptions};

// 默认：逗号分隔、首行为表头、标准 NA token。
let df = read_csv("ohlcv.csv", &ReadCsvOptions::default()).unwrap();
println!("{} rows x {} cols", df.height(), df.width());
```

`path` 接受任意 `AsRef<Path>`（`&str`、`String`、`PathBuf`）。通过 `ReadCsvOptions`（`delimiter`、`has_header`、`na_values`、`keep_default_na`）调整解析。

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

Rust 增量输入可用 `volas::time::Cumulator::append`，它保留开放周期的细粒度 bar。`frame(&self)` 返回独立快照，cumulator 仍可继续使用；完成输入后，`into_frame(self)` 消费 cumulator 并转移输出 buffer；`into_parts(self)` 还返回开放周期及其运行中的 `volas_time::PeriodAggregate`，供实时续算使用。需要显式写出底层类型名时，请将其所属 crate 声明为直接依赖。

`Cumulator::from_frame(&fine, tf, spec)` 构建并摄入初始批次，为消费式输出和首次实时追加预留容量；验证行为与 `new` 后调用 `append` 一致，仍延迟检查未闭合周期的错误。普通 `new` / `append` 构建器保留既有快照容量预算。


原始细粒度数据若包含连续重发，使用 `volas::time::RawFineInput::new(names, columns, timestamps, tz, index_name)`：该入口检查时间非递减且不含 NaT，并在每组连续相等时间戳中保留最后一行，再构造合法 frame。通过 `Cumulator::from_raw(&input, tf, spec)` 或 `append_raw(&input)` 送入累积器；普通 `Index` 与 `DataFrame` 构造始终要求标签唯一。

`time::Agg::reduce` 拒绝空选择或越界选择。`time::aggregate_period` 要求同一周期内非空、严格递增且不含 NaT 的 datetime bar；连续的原始重发经 `time::RawFineInput` 进入，再构造受检的 frame。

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
