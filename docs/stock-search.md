# Stock Search V1

通过原有命令启动 `uv run python -m momentum_screener.signal_ui`，在 sidebar 顶部
选择 **Stock Search**，输入 ticker 和历史日期，点击 **Search** 或按 Enter。
无需加载 Signal CSV。默认仍进入 Signal Research。

查询只读取现有本地 marketData、rpsData、MarketCap 和 company metadata；不联网、
不重算 RPS、不写入数据。当前 Universe 中没有的 ticker 只要有本地保留数据即可查询。

## 日期和指标

Date 默认取 `data/processed/prices/manifest.json` 的 `latest_session`。
Requested Date 必须在 manifest 的 `actual_min_date .. latest_session` 闭区间内；
区间外的日期（包括最新 session 之后的周末）明确报告不可用，不静默向最新数据回退。
区间内周末或 XNYS 休市日解析为之前最近的正式交易日，页面同时显示 Requested Date
与 Actual Session。所有 snapshot 数据使用同一个 Actual Session。

Snapshot 展示原始 Close、Adjusted Close、Daily Change、Volume、AvgVol50、
RPS50/120/250、Market Cap、Turnover 和 MA10/20/50/10W。
Daily Change 使用前一个正式 XNYS session 的 Adjusted Close；缺少前一 session
时为 N/A，不跳过缺口。均线和 AvgVol50 完全复用 Signal Research 的历史计算：
MA10W 使用截至每一行当日的形成中周收盘，AvgVol50 使用严格之前 50 个完整交易日。
Turnover 沿用 `raw_close * volume / market_cap`，UI 仅转换一次百分比。

RPS 只读精确日期的 persisted snapshot，使用现有 `0..100` 有效范围；
INVALID_RPS、缺失及非有限值显示 N/A。缺少价格不使用更早价格填充；只要其他日期
有价格，仍可查看历史图表。可选数据源缺失或读取失败时提示，并继续展示其他来源。
现有 company metadata schema 只提供 Sector / Industry，没有 Company Name。

## 数据与组件边界

- `stock_search_data.py` 无 Streamlit 依赖：`load_search_coverage()` 读取本地覆盖，
  `resolve_search_session()` 解析日期，`load_stock_price_history()` 独立读取历史，
  `load_stock_market_cap()` 读取精确 session 的 cap，`load_stock_snapshot()`
  用已读数据组装 snapshot，不再重复读取价格。
- 历史价格保留明确的 `date/ticker` keys，复用 `read_local_prices()`、
  `compute_moving_averages()` 和 `compute_volume_averages()`；共享 reader 通过可选参数
  `include_raw_close=True` 在同一次 projection 中增加原始 Close，原默认输出不变。
- `stock_search_ui.py` 将 snapshot rendering 与 price history rendering 分开。
  表单编辑不执行查询；独立的 submitted query 在 rerun 中保留，失败的新请求清空当前结果，
  不把旧 ticker 结果标记成新 ticker。最后一次有效查询另有独立 session state。
- `research_charts.py` 保存原有 Plotly builder，`signal_ui.build_price_volume_figure`
  导入路径保持兼容。图表采用同一 `PriceWindow`、蓝色 session 竖线、legend、zoom/pan
  和底部 range slider。默认前一年至查询日，最大前两年至后一年，裁剪至本地数据。
  均线 warm-up 仍在裁剪前执行。可展开的 Historical Price Data 使用同一历史 frame。
- 模式分发先于 Signal CSV early return；输入和 ticker selection 在每次运行时显式
  保留，以避免 Streamlit 清理暂时没有渲染的 widgets。Signals、hidden ticker contexts
  和 Notebook 的现有业务状态不由 Stock Search 修改。

## 缓存与错误

各来源分别使用 Streamlit `cache_data`，snapshot 不另做大型 frame 缓存。
缓存 key 包含 `LocalFile` 的 resolved path、mtime_ns、ctime_ns、size。
marketData 包含 manifest 和相关 warm-up/display 年度 partitions，RPS/MarketCap
包含各自 manifest 与查询年份 partition，metadata 包含 CSV fingerprint。
每次 rerun 重新检查文件标识，因此文件更新、替换、新增和删除会改变 cache identity
或明确报错；读前和读后检查捕获读取中替换，不回退到旧缓存。
缺少主 manifest 时不能确定日期范围，因此显示明确错误且不默认使用系统当天日期。

正常缺失保留 NaN，显示 N/A；损坏、格式错误、文件变化及读取失败会提示具体来源。
没有任何可用行情/指标时显示无有效结果。单日 RPS reader 继续使用项目既有缓存实现。

## 未来 RPS 历史曲线

现有 `rps_storage.read_stock_rps_history()` / `read_rps_history()` 有 ticker/date-range
接口，但目前会校验并完整读取相关年度 partitions，然后在内存中筛选；校验本身也会
读取 partition。因此尚不满足高效单 ticker range query 的一次读取与 predicate pushdown。
本次保持 storage schema 和读取行为不变，没有实现 RPS 历史曲线。

后续应为这个独立历史 reader 增加按日期选择年度 partitions、每年一次读取、
Parquet ticker/date predicates 和必要列 projection，并以 manifest + 相关年度文件
fingerprints 作为 range cache identity。沿用 storage 的 `date` 字段和 RPS 原始排名，
缺失保留 NaN；禁止逐日循环单日 snapshot reader 或重新排名。
新增独立 RPS chart builder/render component，即可使用现有 `PriceWindow` 和 Actual Session，
添加 0–100 Y-axis、87 reference line，并为共享时间轴或同步缩放保留同一日期窗口。

## 验证

`tests/test_stock_search.py` 使用临时 Parquet/manifest 和 Streamlit AppTest，验证
独立打开、日期解析、缺口、RPS、无前视、来源隔离、模式切换及缓存失效。
共享组件回归使用现有 signal UI/data、Notebook、strategy data、RPS storage 和
MarketCap tests。测试不下载行情、不刷新真实数据。
