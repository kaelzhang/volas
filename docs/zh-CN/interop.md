# pandas、NumPy、Arrow 与 DLPack 互操作

本指南说明 DataFrame / Series 的构造和导出，以及 Row 的边界表示。选择和写入时会校验布尔 Series 键的索引；布尔 `MaskedArray` 的掩蔽槽按 `volas.NA` 处理，读取时仅选择 `True` 行，写入赋值时抛出 `ValueError`。相等检查包含索引，并拒绝混合无时区与有时区的 datetime 索引。返回[中文 README](../../README.zh-CN.md)。

显式指定 NumPy dtype 和 `na_value` 时，仅转换有效槽，`na_value` 在目标数组中填充；缺失载荷不触发转换错误或警告，全缺失列也如此。例如 `DataFrame({'qty': [1, None]})['qty'].to_numpy(dtype='float64', na_value=0.5)` 返回 `[1.0, 0.5]`。原生整数直接转换，`dtype='int64', na_value=0` 保留超过 2⁵³ 的整数精度；NumPy 调用失败会把原异常传播给调用方。Frame、Series 和 `exec` 的未定宽文本 dtype（`U` / `str` / `S`）保留 NumPy 对有效槽解析的宽度，并按填充值需要扩宽；`U2` 等显式宽度保留用户指定宽度，遵循 NumPy 的截断行为。分配前保留转换所得的实际 dtype：通用 `datetime64` / `M` 保留 datetime 源的 `ns` 单位（将 datetime 列导出为 `timedelta64` / `m`，或将浮点或布尔列导出为 `datetime64` / `timedelta64`，则在读取任何行前抛出 `DTypeError`）；NumPy void 目标（包括无字段的普通 void 如 `'V'`、`'V0'`、定宽 `np.void` 以及带字段的结构化 / 记录 void 及其子数组包装）在所有导出入口（`to_numpy`、`__array__`、`exec`、`fill_into`）上均先于缺失值检查抛出 `UnsupportedDTypeError`（`TypeError`），如需原始字节请先导出再调用 `.to_numpy().view(...)`；全缺失列通过源 dtype 的空数组交给 NumPy 解析，不读取缺失载荷。

### DataFrame.from_pandas(pdf) -> DataFrame

`DataFrame.from_pandas(pdf, *, nan_to_na=None) -> DataFrame`

**volas 独有的静态方法**——从 `pandas.DataFrame`（`pdf`）构造 volas `DataFrame`，是 `df.to_pandas()` 的逆操作。pandas 仅在此处惰性 import（所以 `import volas` 保持 pandas-free）。可空列保留缺失值，无符号整数在可表示时拓宽为 int64。pandas 的 `object` 列先把标量 NaN 视为缺失，再从有效值推断类型。空字符串及空 `object` 索引导入为字符串索引。Arrow 时间戳和日期列导入为 UTC 瞬时，带时区的时间索引保留其显示时区；导入时检查 datetime 标签严格递增且不含 NaT，整数和字符串标签唯一，无效标签立即抛出 `ValueError`。索引始终作为索引、保留自己的名字（无名索引保持无名），与列相互独立——与索引同名的列照样作为列保留。参见[与 pandas 互操作](#与-pandas-互操作)。

- **pdf** 源 `pandas.DataFrame`。
- **nan_to_na** 仅限关键字的 `bool | None = None`：默认（`None`）将 pandas NumPy 后端浮点列与 object 列的 `NaN` 读为 NA，同时保留可空与 Arrow 后端的掩码及有效 `NaN`；设为 `True` 时将所有有效浮点 `NaN` 转为 NA；设为 `False` 时保留来源中的有效 `NaN`（含 NumPy 后端浮点列与 object 列）。来源中原有的缺失槽始终保持 NA。详见[导入与导出时的 NA 和 NaN](#导入与导出时的-na-和-nan)。

<!-- doc-example: setup
pandas_df = df.to_pandas()
-->
```py
df = DataFrame.from_pandas(pandas_df)   # pandas.DataFrame -> volas DataFrame
```

### DataFrame.from_arrow

`DataFrame.from_arrow(data, *, copy=False, max_bytes=None, nan_to_na=None) -> DataFrame`

**volas 独有的静态方法**——从任何实现 Arrow **C-Stream** 协议（`__arrow_c_stream__`）的对象构造 `DataFrame`：`pyarrow.Table` / `RecordBatch` / `RecordBatchReader`、polars `DataFrame` 等。默认 `copy=False` 借用匹配的数值与 ns-datetime 缓冲区，结果带一个全新的 `RangeIndex`；`copy=True` 创建 owned 快照，多 chunk 来源直接写入最终缓冲区。Arrow 数据不可变；在任何导入对象或视图存活期间，生产方及所有别名都不得再写借用内存。需转换的布局与多 chunk 来源仍会复制。生产方的数组在其值被使用之前先校验：格式错误的数组（缓冲区个数或对齐不符、offsets 越界或非单调、字符串视图越出其缓冲区、非空字符串不是合法 UTF-8）抛出 `ValueError`；缓冲区实际有多大无法校验，由生产方保证，见 [Arrow 导入的信任边界](#arrow-导入的信任边界)。Arrow 中 null 字符串槽位的字节未作规定，volas 从不读取它们。一个帧最多容纳 2⁶⁰ − 1 行（这样每行一个 8 字节单元仍能放进一次分配）：没有列的来源只声明行数而不带任何缓冲区，超过这个上限时抛出 `ValueError`。独立导入的峰值超过其[内存上限](#arrow-导入的信任边界)时抛出 `ValueError`。

- **data** Arrow 来源——任何实现 `__arrow_c_stream__` 的对象。
- **copy** 仅限关键字的 `bool = False`：`True` 创建 owned 快照（含多 chunk 来源）；`False` 借用匹配的数值与 ns-datetime 缓冲区。Arrow 数据不可变，在任何导入对象或视图存活期间，生产方及所有别名都不得再写借用内存。需转换的布局与多 chunk 来源仍会复制。
- **max_bytes** 仅限关键字的 `SupportsIndex | None = None`：独立导入的峰值上限，计入所有批次的物化列、生成的掩码、峰值对齐副本，以及 volas 所拥有的 frame schema、批次目录和各批列目录的存储。生产方的借用缓冲区不计入。上限默认为宿主机物理内存，`max_bytes` 只能降低上限。超出上限抛出 `ValueError`。分配器拒绝或调用方的操作预算不足时抛出 `MemoryError`。它按 Python 的整数协议（`__index__`，其自身抛出的错误原样传播）读取：bool、带掩码的 NumPy 标量或非整数抛出 `TypeError`，负数抛出 `ValueError`。
- **nan_to_na** 仅限关键字的 `bool | None = None`：默认（`None` 或 `False`）保留 Arrow 中有效的浮点 `NaN`；设为 `True` 时将有效浮点 `NaN` 转为 NA。来源中的 null 槽始终保持 NA。详见[导入与导出时的 NA 和 NaN](#导入与导出时的-na-和-nan)。

<!-- doc-example: illustrative -->
```py
df = DataFrame.from_arrow(pa_table)        # pyarrow.Table     -> DataFrame
df = DataFrame.from_arrow(polars_df)       # polars.DataFrame  -> DataFrame
```

> 整张 Arrow 表通过 `DataFrame.from_arrow` 导入。构造字典中的 Arrow 数组会复制为列。

### df.to_numpy(dtype=None, na_value=...) -> np.ndarray

`np.asarray(df)` 和 `np.array(df)` 遵循 `df.to_numpy()` 的二维导出规则，接受 NumPy dtype 并创建新数组。与 Series 一样，传入 `copy=False` 会抛出 `ValueError`。DataFrame 可通过 Arrow 借用列缓冲区。注意：NumPy 的 `np.asarray(obj, dtype=...)` 对 `itemsize == 0` 的无尺寸灵活 dtype（`'V'`、`'U'`、`'S'`）会先剥离 `dtype` 并以 `dtype=None` 调用 `__array__`，再由 NumPy 自行转换，从而绕过 volas 的显式导出校验；指定无尺寸灵活 dtype 时请使用 `to_numpy(dtype=...)`。

同质数值或布尔 frame 保持原 dtype。纯 datetime frame 导出为
`datetime64[ns]`。受支持的混合列导出为含类型化单元格的 object 数组。含 NA 的整数或布尔数据直接导出时抛出 `DTypeError`（`TypeError`）。显式设置
`dtype='object'` 可保留 `volas.NA`。目标 dtype 无法表达缺失时，须给出目标可表示的 `na_value`。填充值只替换 NA。

<!-- doc-example: illustrative -->
```py
from volas import DataFrame

qty = DataFrame({'a': [2**53 + 1, None]})
qty.to_numpy()                            # DTypeError（TypeError）
qty.to_numpy(dtype='int64', na_value=0)   # [[9007199254740993], [0]]
qty.to_numpy(dtype='object')              # 保留 volas.NA
```

`df.to_masked_array()` 返回二维 NumPy 掩码数组，用独立掩码存储 NA。
`to_numpy()` 遇到过期的指标列会报错，先调用 `df.fulfill()`。

### df.to_arrow() -> pyarrow.Table

**volas 独有**——把 DataFrame 导出为 `pyarrow.Table`，在 dtype 匹配处**零拷贝**：数值 / 字符串 / datetime 列缓冲区与 Arrow 共享，`bool` 与空值位图按需重打包。需要`pyarrow`（仅在此处惰性 import）。它是 volas Arrow **C-Stream** 桥接的便捷写法：任何Arrow 消费方都能经标准 `__arrow_c_stream__` PyCapsule 协议直接读取本 frame，无需调用`to_arrow()`，也无需让 volas 依赖 pyarrow。含 NUL 字节的列名无法跨越 Arrow C 接口，会抛出 `ValueError`。

共享同一存储的列只重打包一次布尔值位图和空值位图。导出所需的新缓冲区和流元数据超过宿主机物理内存时抛出 `MemoryError`。

```py
import pyarrow as pa
tbl = df.to_arrow()        # -> pyarrow.Table（共享列缓冲区）
tbl = pa.table(df)         # 等价，经 __arrow_c_stream__ 协议
```

polars 经同一协议读取这个 frame：`polars.from_dataframe(df)`。

返回一个 `pyarrow.Table`。完整零拷贝契约与 DLPack 导出见[与 Arrow、DLPack 互操作](#与-arrowdlpack-互操作零拷贝)。

### df.to_pandas(dtype_backend='numpy_nullable') -> pandas.DataFrame

导出为 `pandas.DataFrame`（pandas 仅在此处惰性 import——它不是运行时依赖）。`DatetimeIndex` 可往返，`RangeIndex` 连同步长隐式导入和导出。反向桥接是 [`DataFrame.from_pandas`](#dataframefrom_pandaspdf---dataframe)。

- `numpy_nullable` 是默认后端。可空数组保留掩码，浮点数据保留宽度及有效 NaN。
- `numpy` 后端在普通浮点数组中用 NaN 表示 NA 和有效 NaN。含 NA 的整数列导出为 float64 时，`±2**53` 内的所有整数均精确；超出该范围除非 `float64` 能精确表示（例如 `2**60` 被接受，而 `2**53 + 1` 会报错），否则触发 `PrecisionLossError`（`ValueError`）。
- `pyarrow` 后端用 Arrow 支撑单元格，并保留独立的有效位。

```py
pdf = df.to_pandas()
pdf_arrow = df.to_pandas(dtype_backend='pyarrow')
```

单独一列也以同样的方式导出：`series.to_pandas(dtype_backend=...)` 就是本方法对该列给出的 `pandas.Series`，带有它的名字和索引。

往返细节见[与 pandas 互操作](#与-pandas-互操作)。

### df.to_csv(path=None, ...) -> str | None

把 frame 写成 CSV——pandas `to_csv` 的一个子集。给了 `path` 就写文件并返回 `None`；`path=None` 则把 CSV 作为 `str` 返回。

- **path?** `str | os.PathLike | None = None` 输出文件；`None` 时返回字符串。
- **sep?** `str = ','` 字段分隔符：引号和换行符以外的单字节字符（与 `read_csv` 规则相同），否则抛 `ValueError`。
- **index?** `bool = True` 是否把行索引写成第一列。
- **header?** `bool = True` 是否写列名表头行。
- **na_rep?** `str = ""` 是 NA 写入的字段值。有效浮点 NaN 写为 `NaN`。
- **columns?** `list[str] | None = None` 要写出的列及其顺序；`None`（默认）写出**所有**列。
- **float_format?** `str | None = None` printf 风格的浮点格式，例如 `'%.2f'`：`%[.N]f`、`%[.N]e` 或 `%[.N]g`。`N` 最大为 1074——最小的 float64 所需的小数位数，任何值在此之后都没有有效数字；更大的 `N` 会抛 `ValueError`。

默认情况下，`to_csv` 会写出 **frame 持有的每一列——包括 directive（计算）列**。像 `ma:3` 这样的 directive 列一旦物化就是一个真实的列（计入 `df.columns`），因此会和原始 OHLCV 列一起被导出，预热期的 NA 默认写为空字段。想精确控制写哪些列，传 `columns=`——比如只导出原始列。和所有批量读取一样，`to_csv` 也要求 frame 处于刷新态：`append` 之后请先调用 `fulfill()`，否则在缓存列过期时会直接报错。

#### CSV 往返

写出索引时可以选择 0 列、1 列或多列数据。读取时使用相同的分隔符和表头选项，并用 `index_col=0` 将第一列用作行索引。有表头时会保留空白索引名。推断后的标签须有效且唯一，datetime 标签还须严格递增。

CSV 存储文本，读取时重新推断 dtype。例如字符串标签 `"001"` 和 `"2"` 可能读成整数 `1` 和 `2`，而 `"001"` 和 `"1"` 可能变成重复标签。用 `parse_dates` 恢复 datetime 列，用 `tz` 恢复带时区 datetime 索引的显示时区。这类索引写出的标签带有数字偏移量。较窄的数值 dtype、空列或全缺失列的 dtype 可能丢失，`float_format` 也可能对数值舍入。

`read_csv` 始终将空字段（包括带引号的空字符串）读作缺失。它还识别 `na_values` 指定的标记，以及默认开启的 `keep_default_na=True` 所启用的内置标记（`#N/A`、`#N/A N/A`、`#NA`、`<NA>`、`N/A`、`NA`、`NULL`、`None`、`n/a`、`null`）。自定义 `na_rep` 需要匹配的读取标记。例如，用 `na_rep="MISSING"` 写出后，读取时传入 `na_values=["MISSING"]`。缺失单元格和匹配任一启用标记的有效文本都会读成 `volas.NA`。如果字符串索引标签被读成缺失，读取会抛出 `ValueError`。可设置 `keep_default_na=False` 来保留与内置标记相同的标签，或从 `na_values` 中省略对应的自定义标记。空标签始终被读成缺失。声明为日期的列和通过 `date_unit` 读取的纪元索引列都将大小写不敏感的 `NaT` 读成缺失，即使设置了 `keep_default_na=False`。日期数据列保留 NA，日期索引的缺失标签抛出 `ValueError`。未声明类型且标签全为缺失时，索引列可能推断为 `float64`，从而在检查索引 dtype 时抛出 `DTypeError`。 [读取参数](../../README.zh-CN.md#read_csv)

只含一个空字段的记录写成 `""`，读取时仍计为一行。例如单列 `index=False` 导出中的空字段，或没有数据列、只有无名索引时的表头。`index=False` 且未选任何列时，`to_csv` 抛出 `ValueError`。

```py
from volas import DataFrame

df = DataFrame({
    'open':   [1.0, 2, 3, 4, 5],
    'high':   [2.0, 3, 4, 5, 6],
    'low':    [0.5, 1, 2, 3, 4],
    'close':  [1.5, 2.5, 3.5, 4.5, 5.5],
    'volume': [10, 20, 30, 40, 50.0],
})
df['ma:3']                                # 物化一个 directive（计算）列
df.fulfill()                              # 批量导出前先刷新缓存

# 默认：每一列都会写出——包含 ma:3 这个 directive 列：
df.to_csv(index=False)
# 'open,high,low,close,volume,ma:3\n1.0,2.0,0.5,1.5,10.0,\n...,2.5\n...'
# ma:3 随原始列写出，预热期的 NA 为空字段。

# 传 columns= 精确选择写哪些列——这里只写原始列：
df.to_csv(index=False, columns=['open', 'high', 'low', 'close', 'volume'])
```

### Series

`df[col]` 和 `df[directive]` 返回一个 `Series`：一条具名的一维列，API 与pandas 兼容，包括算术 / 比较 / 逻辑运算符、`.sum()` / `.mean()` / `.std()` / …、`.shift()` / `.diff()` / `.fillna()`、`.iloc` / `.loc`、`.to_numpy()` /`.to_list()`。完整列表见[其余与 pandas 一致的 API](../../README.zh-CN.md#其余与-pandas-一致的-api)。`Series` 没有公开的构造函数，只能通过索引 `DataFrame` 得到。

```py
s = df['close']
s.name                 # 'close'
(s - s.shift(1)).mean()
df['ma:5 > ma:20']     # directive 也返回 Series（这里是 bool）
```

除 pandas 兼容 API 外，`Series` 还把 TA-Lib 的 15 个 **Math Transform** 函数暴露为方法——`acos` `asin` `atan` `ceil` `cos` `cosh` `exp` `floor` `ln` `log10` `sin` `sinh` `sqrt` `tan` `tanh`：

```py
df['close'].ln()
df['high'].sqrt()
```

`datetime64[ns]` Series 暴露 pandas 风格的 `.dt` 访问器：日历分量（`year` `month` `day` `hour` `minute` `second` `microsecond` `nanosecond` `quarter` `dayofweek` `dayofyear` `days_in_month`）、日历谓词（`is_month_start` …`is_year_end`、`is_leap_year`）、名称（`day_name()` / `month_name()`）、格式化（`strftime(fmt)`）、bar 对齐（`floor(freq)` / `ceil(freq)` / `round(freq)` /`normalize()`）以及 `isocalendar()`。某个元素缺失时，各分量都返回 `NA`：

<!-- doc-example: setup
df = DataFrame({'time': ['2024-01-02 09:30:00', '2024-01-02 09:47:00'], 'close': [1.0, 2.0]})
-->
```py
t = volas.to_datetime(df['time'])
t.dt.hour                  # int64 Series，0..23
t.dt.dayofweek             # 周一=0 .. 周日=6
t.dt.floor('15min')        # 对齐到 15 分钟 bar
```

### Series.from_arrow

`Series.from_arrow(data, name=None, *, copy=False, max_bytes=None, nan_to_na=None) -> Series`

**volas 独有的静态方法**——从任何实现 Arrow **C-Data** 数组协议（`__arrow_c_array__`）的对象构造 `Series`，例如 `pyarrow.Array`，也接受 `pyarrow.ChunkedArray`。多个 chunk 在导入预算内物化为一列。默认 `copy=False` 借用匹配的数值与 ns-datetime 缓冲区，结果带一个全新的 `RangeIndex`；`copy=True` 创建 owned 快照。Arrow 数据不可变；在任何导入对象或视图存活期间，生产方及所有别名都不得再写借用内存。需转换的布局仍会复制。格式错误的数组抛出 `ValueError`，与 [`DataFrame.from_arrow`](#dataframefrom_arrow) 相同。

- **data** 实现 `__arrow_c_array__` 的对象或 `pyarrow.ChunkedArray`。输入类型不满足要求时抛出 `TypeError`。
- **name?** `str | None = None` 结果 `Series` 的名字。
- **copy** 仅限关键字的 `bool = False`：`True` 创建 owned 快照；`False` 借用匹配的数值与 ns-datetime 缓冲区。Arrow 数据不可变，在任何导入对象或视图存活期间，生产方及所有别名都不得再写借用内存。需转换的布局仍会复制。
- **max_bytes** 仅限关键字的 `SupportsIndex | None = None`：导入最多可物化的字节数，读取与取值范围与 [`DataFrame.from_arrow`](#dataframefrom_arrow) 相同。
- **nan_to_na** 仅限关键字的 `bool | None = None`：默认（`None` 或 `False`）保留 Arrow 中有效的浮点 `NaN`；设为 `True` 时将有效浮点 `NaN` 转为 NA。来源中的 null 槽始终保持 NA。详见[导入与导出时的 NA 和 NaN](#导入与导出时的-na-和-nan)。

<!-- doc-example: setup
pa_array = pa.array([1.0, 2.0])
pa_table = pa.table({'close': pa_array})
-->
```py
s = Series.from_arrow(pa_array, name='close')   # pyarrow.Array -> Series
```

### series.to_numpy(dtype=None, na_value=...) -> np.ndarray

稠密数值列和布尔列保留原 dtype。含 NA 的整数列和布尔列直接导出时抛出
`DTypeError`（`TypeError`）。显式指定包含 NA 表示的 dtype，或用 `na_value` 填充 NA。普通浮点数组将 NA 与有效 NaN 均编码为 NaN。

`series.to_masked_array()` 返回一维 NumPy 掩码数组，保留区分 NA 与有效 NaN 所需的信息。掩码为真表示该槽是 NA。

文本列默认导出为保留 `volas.NA` 的 object 数组。

```py
from volas import DataFrame, NA

frame = DataFrame({'text': ['a', None], 'integer': [1, None]})
text, integer = frame['text'], frame['integer']
assert text.to_numpy()[1] is NA
assert text.to_numpy(dtype='object')[1] is NA
assert integer.to_numpy(dtype='object')[1] is NA
```

### series.to_arrow() -> pyarrow.Array

**volas 独有**——把列导出为 `pyarrow.Array`，在 dtype 匹配处**零拷贝**（数值 / 字符串/ datetime 缓冲区与 Arrow 共享，`bool` 与空值位图按需重打包）。需要 `pyarrow`（惰性import）。它是 volas Arrow **C-Data** 桥接的便捷写法：任何 Arrow 消费方都能经标准`__arrow_c_array__` PyCapsule 协议直接读取本 series。

```py
import pyarrow as pa
from volas import DataFrame

series = DataFrame({'value': [1.5, 2.0]})['value']
arr = series.to_arrow()    # -> pyarrow.Array（共享缓冲区）
arr = pa.array(series)     # 等价，经 __arrow_c_array__ 协议
```

返回一个 `pyarrow.Array`。本列还可经 DLPack 零拷贝导出到 NumPy / PyTorch / JAX（`np.from_dlpack(series)`）——见[与 Arrow、DLPack 互操作](#与-arrowdlpack-互操作零拷贝)。

### Row

`df.iloc[i]` 和 `df.loc[label]` 返回一个 `Row`：一条单独记录，`.name` 是它的索引标签。`Row` **没有公开构造函数**（`Row(...)` 会抛`TypeError: No constructor defined for Row`）；只能通过索引 frame 获得，也可以把它传给 `df.append`。

<!-- doc-example: setup
df = sample_bars()
-->
```py
row = df.iloc[-1]      # 最新 bar
row.name               # 它的索引标签（DatetimeIndex 下是一个 Timestamp）
row.to_dict()          # {列: 值}
row.to_numpy()         # 数值单元格组成的 1 维 ndarray
```

`Row.to_numpy(dtype=None, na_value=None)` 在分配数组前校验目标 dtype 与该行的单元格值。

## 与 pandas 互操作

pandas **不是**运行时依赖；这些桥接只在被调用时才惰性 import pandas，所以`import volas` 仍然不需要 pandas。

<!-- doc-example: setup
pandas_df = sample_bars().to_pandas()
-->
```py
from volas import DataFrame

df = DataFrame.from_pandas(pandas_df)  # numeric / bool / str / datetime 原生；带时区 DatetimeIndex 可无损往返；
                                   # nullable Int64 / boolean / string 列会读回为 int / bool / str + volas.NA
pdf = df.to_pandas()                              # Int64 和 boolean 保留 pd.NA
pdf_numpy = df.to_pandas(dtype_backend='numpy')    # 含 NA 的 int 导出为含 NaN 的 float64
df.to_csv('out.csv', index=True)   # pandas to_csv 的一个子集；path=None 时返回一个 str
```

### 导入与导出时的 NA 和 NaN

列表、普通 NumPy 数组中的浮点 NaN 默认有效，`None` 为 NA。pandas 的 NumPy 后端浮点列和 object 列默认把 NaN 读为 NA。NumPy 掩码数组、pandas
可空或 Arrow 后端和 Arrow 保留来源掩码及有效 NaN。CSV 空字段和指定文本标记读为 NA，其他浮点 NaN 文本读为有效值。缺失文本标记与原字段精确匹配。仅含空白的字段须把原样文本列入 `na_values` 才算缺失，否则按文本保留，在日期列中则抛出 `ValueError`。

普通 NumPy datetime 数组和掩码数组中未被遮蔽的 `NaT` 都读为 NA。被掩码遮蔽的槽直接读为 NA，无需读取载荷。

`nan_to_na=True` 将有效 NaN 转成 NA。`False` 保留来源中的有效 NaN，也可覆盖 pandas NumPy 后端的默认分类。来源中原有的缺失槽仍是 NA。读取 Parquet 时，先得到 Arrow 表，再调用 `DataFrame.from_arrow(table)`。

```py
import math
import numpy as np
import pandas as pd
from volas import DataFrame, NA

s = DataFrame({'x': [float('-inf'), None, float('nan'), float('inf')]})['x']
assert s.iat[1] is NA
assert math.isnan(s.iat[2])
assert s.count() == 3 and s.na_count() == 1 and s.nan_count() == 1
assert s.to_masked_array().mask.tolist() == [False, True, False, False]
values = s.to_numpy()
assert np.isneginf(values[0]) and np.isposinf(values[3])
assert np.isnan(values[1:3]).all()

pdf = pd.DataFrame({'x': [float('nan')]})
assert DataFrame.from_pandas(pdf)['x'].iat[0] is NA
assert math.isnan(DataFrame.from_pandas(pdf, nan_to_na=False)['x'].iat[0])
```

### datetime 列是 UTC 瞬时

datetime **列**存储的是绝对瞬时（UTC 纪元纳秒），本身不带时区——只有 `DatetimeIndex` 携带时区。任意时区（或 naive）的 pandas 列都按其瞬时读入；凡是能表达时区的导出，一律标为 **UTC**：

| 导出 | datetime 列变成 |
|---|---|
| `to_pandas()`（`numpy_nullable` / `numpy` 后端） | `datetime64[ns, UTC]` |
| `to_pandas(dtype_backend='pyarrow')` | `timestamp[ns, tz=UTC][pyarrow]` |
| `pa.table(df)` / `pa.array(s)` / `to_arrow()` | `timestamp[ns, tz=UTC]` |
| `s.to_list()` / `to_dict()` / `items()`、单元格、`to_numpy(dtype='object')` | `Timestamp(..., tz='UTC')`（`NaT` 为 `volas.NA`） |
| `s.dt.tz` | `'UTC'`（`.dt` 字段读取 UTC 挂钟时间） |
| `to_numpy()` / `__array__` | 相同 UTC 瞬时的 `datetime64[ns]`（NumPy 没有时区） |
| `s.dtype` / `df.dtypes`、`repr`、`to_csv` | 不变：dtype 仍为 `datetime64[ns]`（dtype 名中不含时区），repr / CSV 文本显示不带偏移的 UTC 挂钟时间 |

因此瞬时永远没有歧义，但**源列的时区不会被保存**：pandas 的 `datetime64[ns, Asia/Shanghai]` 列会以 `datetime64[ns, UTC]`（相同瞬时）返回。通过转换恢复时区——在 pandas 中，或在 volas 中经由索引：

<!-- doc-example: setup
df = DataFrame({'t': to_datetime(['2024-01-02 09:30', '2024-01-02 09:31']), 'close': [1.0, 2.0]})
-->
```py
pdf = df.to_pandas()
pdf['t'] = pdf['t'].dt.tz_convert('Asia/Shanghai')      # pandas：重新标注时区

df.set_index('t').tz_localize('UTC').tz_convert('Asia/Shanghai')
# volas：列的 UTC 瞬时变成锚定 UTC 的索引，再重新标注时区
```

naive 的 pandas datetime 列同样按 UTC 瞬时读入，因此也会导出为 `datetime64[ns, UTC]`（如有需要，在 pandas 中用 `.dt.tz_localize(None)` 去掉时区）。

各后端的 dtype 规则见 [pandas 导出](#dfto_pandasdtype_backendnumpy_nullable---pandasdataframe)。

## 与 Arrow、DLPack 互操作（零拷贝）

volas 的每个 dtype 列各持有一块连续缓冲区（字符串列也是 Arrow 原生布局），因此跨到 Arrow 与 DLPack 的消费方时**无需拷贝**——消费方借用同一段字节，由 volas 负责保活。

```py
import pyarrow as pa, numpy as np

# Arrow C-Data / C-Stream —— pyarrow、polars 等通过标准 PyCapsule 协议
#（__arrow_c_array__ / __arrow_c_stream__）直接读取 volas。
pa.array(df['close'])              # Series   -> pyarrow.Array（共享缓冲区）
pa.table(df)                       # DataFrame -> pyarrow.Table（单个 RecordBatch）
df['close'].to_arrow()             # pa.array(...) 的便捷写法

Series.from_arrow(pa_array, name='close')   # 默认借用匹配缓冲区
Series.from_arrow(pa_array, name='close', copy=True)   # owned 快照
DataFrame.from_arrow(pa_table)              # Arrow table -> DataFrame

# DLPack —— NumPy / PyTorch / JAX 借用一个稠密的数值（或 bool）列。
np.from_dlpack(df['close'])        # 零拷贝 ndarray 视图
```

高层入口——[`df.to_arrow`](#dfto_arrow---pyarrowtable) /[`DataFrame.from_arrow`](#dataframefrom_arrow)、[`series.to_arrow`](#seriesto_arrow---pyarrowarray) /[`Series.from_arrow`](#seriesfrom_arrow)——在 Usage 下有说明。它们建立在以下**标准协议方法**之上，Arrow / 数组消费方会自动调用它们（所以你很少需要自己调用）：

- **`Series.__arrow_c_array__`**——Arrow C-Data 数组协议；返回 `(schema, array)`PyCapsule 二元组，让 `pa.array(s)` / `pl.Series(s)` 读取一列。
- **`Series.__arrow_c_schema__`**——只含 schema 的那一半（列的 Arrow dtype）。
- **`DataFrame.__arrow_c_stream__`**——Arrow C-Stream 协议；frame 作为单个`RecordBatch`，让 `pa.table(df)` / `pl.from_dataframe(df)` 读取一个 frame。

两个导出方法都接受协议的可选参数 `requested_schema`（一个 `arrow_schema` capsule，`pa.array(s, type=...)` / `pa.table(df, schema=...)` 会传入）。按 Arrow PyCapsule Interface 的 [schema requests](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html#schema-requests) 规定，volas 始终导出原生类型，由消费方转换：请求是同一数据的另一种表示时尽力满足，否则抛出 `DTypeError`（`TypeError`，“incompatible Arrow requested_schema: …”）。frame 的请求必须是 struct，字段数与列数相同，字段名按顺序与列名一致；每个字段（或 Series 请求）的类型必须是 volas 能读取、且能表示该列取值的扁平 Arrow 类型：数值列为任意数值类型，bool 列为 `bool`，`str` 列为 `string` / `large_string` / `string_view`，datetime 列为任意 `timestamp`，或以整数为键、值为上述类型的字典。不比较字段 metadata 与可空性。传入的不是 `arrow_schema` capsule 时抛出异常（`TypeError`；名称不同的 capsule 抛出 `ValueError`）。
- **`Series.__dlpack__` / `Series.__dlpack_device__`**——DLPack 协议，让`np.from_dlpack(s)` / `torch.from_dlpack(s)` 借用一个稠密的数值 / bool 列。借来的视图是**只读**的（带版本号 DLPack 的标志位），写穿它无法绕过写时复制而改坏帧；无法接收该标志位的 1.0 之前的旧消费方，则改为得到一份独立副本。`np.from_dlpack(s, copy=True)` 返回一份独立的**可写**副本。非 CPU 设备或 stream 会被拒绝（`BufferError`）；含缺失值的列（DLPack 无空值掩码）或 str/datetime 列会抛错。

**Arrow 导入契约。**Arrow 数据不可变。`Series.from_arrow(array)`／`DataFrame.from_arrow(table)` 默认 `copy=False`，借用匹配数值与 ns-datetime 的缓冲区；生产方及所有别名在任何导入对象或视图存活期间都不得写借用内存。`copy=True` 创建 owned 快照，隔离后续生产方写入对原列、缓存、续算状态或检查点的影响；导入期间不得并发写输入。需转换的布局仍会复制，多 chunk 列也总会复制（各 chunk 不共享可借用的缓冲区），每个 chunk 按其自身的缓冲区和字典读取。volas 无法原地读取的合法缓冲区同样会复制（见下文的缓冲区对齐）。直接 NumPy 导入保持复制。

**持有的 Series 或导出是快照。**`df['close']`、`np.from_dlpack(df['close'])` 和 `to_arrow()` 与列共享存储，持有的是取出那一刻帧里的行。之后的 `append` 在同一块存储里写到这些行之后——持有 Series 或导出不会让 append 复制整列或整个索引标签——并且透过快照看不到新行。改写一个仍存活的快照可能持有的行（用最后一个标签重发的 bar、单元格写入）会先把该列复制一次：此后帧的这一列拥有自己的存储，后续改写重新原地进行，直到又保留了新的快照。在最后一次取快照之后追加的行原地改写。如果循环里每个 tick 都修订正在形成的 bar，请读取标量（`df['rsi:14'].iloc[-1]`）或在下一次 `append` 之前释放上一个 Series，而不要一直持有覆盖形成行的 Series：这样的 Series 每个 tick 都要让该列付出一次 O(行数) 的复制。同一规则也适用于列的空值位图和所有类型的索引，包括字符串标签：append 原地写到被持有的快照之后。位图把 64 行打包成一个字；最后一个未写满的字是快照和下一次 append 都会碰到的那一个，所以在被持有的快照之后改写或追加只复制这一个字，从不复制整个位图。

**零拷贝导出契约**：原生数值、ns-datetime 和字符串数据共享只读缓冲区。其余重打包有：

- **导入时**的每个字符串列（`string` / `large_string`，无论是否切片）——拷贝进 volas 自有缓冲区并在拷贝上校验（offsets 在范围内且单调、每个非空值是合法 UTF-8；null 槽位未作规定的字节被丢弃），因此生产方在导入之后改写自己的缓冲区不会影响 volas 列；
- **`bool`**——volas 每个值存一个字节，Arrow 存一个*位*；
- **空值位图**（每行一位），用于含 NA 的列；
- 仅在**导入时**：`string_view`（物化为连续字节）、粗于纳秒的时间戳（重新缩放；单位换算溢出或有效值触碰 `i64::MIN` `NaT` 哨兵时抛出 `OutOfBoundsError`（`OverflowError`））、`Decimal128` / `Decimal256`（→ `f64`，超过约 15 位**有损**——精确价格请上游保持字符串）、窄/无符号整数（→ `i64`；超过 `i64::MAX` 的 `UInt64` 无法无损表示，抛出 `OutOfBoundsError`（`OverflowError`））、字典 / 类别（categorical）列（解码为其取值）、无类型的 `Null` 列（→ 全 NA 的 `f64` 列）、`Date32` / `Date64`（→ 纳秒 datetime）。其余 Arrow 类型在读取任何缓冲区之前抛出 `UnsupportedDTypeError`（`TypeError`），并给出其 C 格式（例如 `unsupported Arrow column format "w:64"`）；schema 不是列结构体（struct）的 stream 会抛出 `ValueError`。

**边界上的 NA。** Arrow 将 NA 写入空值位图，有效 NaN 保留在数据缓冲区。 DLPack 接受带有效 NaN 的稠密数值列，遇 NA 则报错。

<!-- doc-example: setup
df = DataFrame({'qty': [1, None, 3]})
-->
```py
df['qty'].to_numpy(dtype='int64')                # DTypeError（TypeError）：整型目标需要可表示的 NA 填充值
df['qty'].to_numpy(dtype='int64', na_value=0)    # 或用 na_value 填充空洞
pa.array(df['qty'])                              # 无损：保留 int64 + 空值位图
```

**时区。** Arrow 表没有*索引*，因此帧的索引（及其时区）不会被携带，`from_arrow` 返回全新 `RangeIndex`。datetime 列导出为 `timestamp[ns, tz=UTC]`（见 [datetime 列是 UTC 瞬时](#datetime-列是-utc-瞬时)）；导入的任意时区（或无时区）timestamp 列都变成其精确瞬时，时区本身不保留。导入后用 `set_index` + `tz_localize('UTC')` + `tz_convert` 重新标注时区。

### Arrow 导入的信任边界

Arrow C-Data 与 C-Stream 接口交过来的是裸指针，以及生产方为它们声明的长度。任何消费方都无法得知一个指针背后实际有多少内存，因此导入时会校验结构体及其内容所声明的一切，其余部分依赖生产方保证。

**volas 校验什么。**解引用之前，校验 capsule 载荷、stream、各子数组和字典的结构体指针均存在且对齐，并确认 array 与 schema capsule 互不重叠。在 arrow-rs 读取任何内容之前，校验 schema 的形状和 C 结构体的字段。stream 是由列组成的结构体，列没有子 schema，且至多有一层字典，字典的取值是普通列，因此指针成环的 schema 会被拒绝。校验内容包括格式、非负且缓冲区跨度不超出内存范围的 `length` 与 `offset`、不超过长度且有有效位图支撑的空值计数、与格式及其 schema 相符的缓冲区个数和子数组个数、每列是否包含 stream 批次的行窗口（`offset + length`），以及布局所需的每个指针是否存在，还有 decimal 的精度与小数位（`decimal128` 的精度为 1 到 38 位整数、`decimal256` 为 1 到 76 位，小数位不超过该上限，为正时也不超过精度）。声明 `null_count == 0` 且仍提供有效位图时，volas 核查位图中没有空值，因为 arrow-rs 可能直接丢弃该位图。导入前也会校验 arrow-rs 自身会读取的值及其对齐，包括字符串数组的最后一个 offset，以及不得为负的字符串视图（string view）缓冲区大小。使用任何值前，校验其余的布局与对齐、每个字符串 offset（在范围内且单调）、每个字符串视图（按声明的大小落在它所指的数据缓冲区之内），以及每个非空字符串的 UTF-8。格式错误的字段抛出 `ValueError`。volas 不读取 schema 的 metadata，只导入名字、类型与可空性。

**缓冲区对齐。**Arrow 按缓冲区元素的宽度对齐缓冲区，最多对齐到 8 字节；这样对齐的缓冲区无论位于何处都合法：IPC 流或文件把每个缓冲区填充到 8 字节，因此内存映射的 `string_view`、`decimal128` 或 `decimal256` 列可能从 16 字节边界之后 8 字节处开始。这样的列经 `__arrow_c_array__` 与 `__arrow_c_stream__` 都能导入，`copy=False` 与 `copy=True` 均可。volas 只能在 16 字节边界上原地读取视图或 decimal 值，因此先复制该缓冲区中数组窗口内的部分：每个视图或 `decimal128` 单元格 16 字节、每个 `decimal256` 单元格 32 字节，窗口之外的单元格从不复制；导入在将该批写入最终列后释放对齐副本。下文的内存预算计入最终列存储和单批对齐副本的最大总量。低于 Arrow 对齐的缓冲区（`int32` 键或 offsets 不在 4 字节边界上，8 字节元素、视图或 decimal 不在 8 字节边界上）属于格式错误：`ValueError` 会写明该缓冲区及这条规则，例如 `the views buffer is not aligned to 8 bytes (Arrow aligns a buffer to the width of its items, at most 8 bytes)`。

**内存预算。**有些布局声明的单元格不由任何内存支撑：`null` 列根本没有缓冲区，字典编码列则把取值复制进其键指向的每个单元格。几 KB 的合法 Arrow 就能这样声明出数 TB，而允许内存超额分配（overcommit）的操作系统会批准这样的分配，等到写入时再杀死进程。因此导入在分配列存储之前，先统计它将物化的字节数，覆盖所有批次的所有列：每个单元格 8 字节（`int32` 与 `float32` 为 4 字节，`bool` 为 1 字节）；`str` 列另计其文本，以及每个单元格一个、再加一个的 8 字节 offset；有缺失值的列还计每个单元格 1 位、按 8 字节字取整的有效性位图。借用导入的列只计它构建的掩码；为原地读取而复制的缓冲区计入其窗口的字节数（见上文的缓冲区对齐）。独立的 `Series.from_arrow` 和 `DataFrame.from_arrow` 在峰值超过有效上限时抛出 `ValueError` 并给出该大小（`the Arrow import would materialize N bytes, over …`）。上限默认为宿主机物理内存，`max_bytes` 可以降低上限。在其他操作中导入 Arrow（例如从列映射构造 DataFrame）共用该操作的预算，预算拒绝时抛出 `MemoryError`。预算之内的分配若仍被宿主机拒绝，则抛出 `MemoryError`。

流式导入还计入 volas 所拥有的 schema、批次目录和各批列目录的已分配容量。仅 schema 即超出上限时，导入会在请求首批数据前拒绝。目录与待物化数据的下限之和超过预算时，导入停止请求后续批次。规划期间保留生产方已分配的缓冲区，其字节数不计入上限。通过预算检查后，先分配最终列，再逐批对齐、校验并写入，在处理下一批之前释放该批的缓冲区。

**生产方保证什么。**每个缓冲区实际持有数组的 `length` 与 `offset`、字符串 offsets 和字符串视图大小所声明的字节。若数组声明的多于生产方实际分配的——例如一个本身合法的数组带着超大的 `offset`，或字符串视图大小超过其缓冲区——导入就会读取不属于该数组的内存，可能读到别处的字节，也可能使进程崩溃。pyarrow、polars 等 Arrow 库导出的数组都满足这一保证。

**不可信数据。**不要把不可信生产方的 Arrow 结构体直接交给 `from_arrow`。应以 Arrow IPC 字节接收数据，用 `pyarrow.ipc` 读取（它按数据到达时所在的消息限定每个缓冲区的范围），再用 `validate(full=True)` 校验，然后用符合进程可用内存的 `max_bytes` 导入得到的 pyarrow 对象：合法的 IPC 仍可能声明多于其消息所携带的单元格（见上文的内存预算）。

### NumPy 逐列目标转换

浮点导出保留 F32 或 F64 宽度，普通浮点数组用 NaN 代表 NA 和有效 NaN。显式 dtype 按列读取有效槽，并检查目标能否表达有效值。`na_value` 只填 NA。目标没有缺失表示时，须提供可表示的填充值。字符串列导出到数值、布尔或 datetime / timedelta 目标（包括 `DataFrame.to_numpy`、`Series.to_numpy`、行导出与 `exec`；如需转换时间文本请先调用 `to_datetime`）、datetime 列导出到 `timedelta64` 目标、浮点或布尔列导出到 `datetime64` / `timedelta64` 目标，以及数值/时间目标传入 `str` 类型的 `na_value`（或时间目标传入 `int` 等非时间类型），均抛出 `DTypeError`（`TypeError`）；整数或 datetime 纪元纳秒值仅在目标浮点（`float64` / `float32` / `float16`）能精确容纳时才导出（`±2**53`、`±2**24`、`±2**11` 内的所有整数均精确；在目标有限范围内需超过 53 / 24 / 11 位有效位且目标无法精确表示时抛出 `PrecisionLossError`，即 `ValueError`，例如 `2**60` → `float64` 被接受而 `2**53 + 1` 报错；整数超出 `float16` 有限范围 `±65504` 则抛出 `OutOfBoundsError`，即 `OverflowError`），非整数浮点导出到整数目标同样抛出 `PrecisionLossError`（`ValueError`）；有限浮点超出 `float32` / `float16` 范围、`±inf` 转整数或定宽量级溢出抛出 `OutOfBoundsError`（`OverflowError`），范围内的浮点向窄浮点导出时按 IEEE 最近值舍入；有效 `NaN` 转换或导出到整数或布尔目标（包括 `astype('bool')` 与 `to_numpy(dtype='bool')`）抛出 `InvalidCastValueError`（`ValueError`）。详见[错误处理](../../README.zh-CN.md#错误处理)。

显式 dtype 与 `na_value` 一起使用时，每列保留自己的源 dtype，只选择有效槽。由 NumPy 统一解析共同目标的单位、kind 和 itemsize，再从各列源表示转换，在目标中填缺失槽，最后组装。datetime 与数值混合时，datetime 仍按源 ns 单位转换，数值 epoch 计数按解析后的目标单位解释；不先压成裸 i64／f64／object 矩阵。未定宽 U／S 的宽度同时容纳有效值和填充值；定宽 `'U<n>'` / `'S<n>'` 按 NumPy 语义截断超长值与 `na_value`。文本目标会静态校验 `na_value` 类型：`'U'` 目标仅接受 `str`，`'S'` 目标仅接受 `bytes` 或 ASCII `str`（非 ASCII 文本数据值或 `na_value` 抛出 `InvalidCastValueError`，即 `ValueError`），NumPy `StringDType` 目标仅接受 `str` 或该 dtype 声明的 `na_object` 哨兵；其余类型的 `na_value` 均抛出 `DTypeError`（`TypeError`）。整数列导出到布尔目标（`'?'`）遵循 NumPy 真值语义（`0` → `False`，非零 → `True`），有效浮点 `NaN` 在 `astype('bool')` 与 `to_numpy(dtype='bool')` 中均抛出 `InvalidCastValueError`（`ValueError`），布尔目标的 `na_value` 接受 `bool`、`int`、`float`（按真值转换），拒绝 `str` 及其他类型并抛出 `DTypeError`（`TypeError`）。`datetime64` 目标的 `na_value` 仅接受 `Timestamp`、`np.datetime64`、`datetime.datetime`（无时区按 UTC 解释，有时区转为 UTC 瞬时）或 `datetime.date`，并按目标单位精确换算（亚单位余数抛出 `PrecisionLossError`，越界抛出 `OutOfBoundsError`，`str`/`int` 等类型抛出 `DTypeError`）；`timedelta64` 目标的 `na_value` 仅接受 `np.timedelta64` 或 `datetime.timedelta` 并按目标单位精确换算（日历与定长单位族不匹配含跨族 `NaT`，以及 `str`/`int` 等非时长类型均抛出 `DTypeError`，亚单位余数抛出 `PrecisionLossError`，越界抛出 `OutOfBoundsError`）。
