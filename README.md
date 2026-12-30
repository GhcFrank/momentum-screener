# Momentum Screener

## Signal Research UI

安装项目依赖后启动：

```bash
uv run python -m momentum_screener.signal_ui
```

浏览器自动打开 <http://127.0.0.1:8000>；终端保持运行，`Ctrl+C` 停止。
Each line can be either a CSV file path or a directory path. A directory loads all CSV files directly inside that directory; subdirectories are not scanned.
默认 signal folder 为 `/home/gooder/momentum-screener-research/`，可自由修改。
点击 **Load Signals**，选择日期及一个或多个 strategy；多选时显示 ticker 严格交集。
结果表显示本地 RPS storage 的 RPS20/RPS50/RPS120/RPS250（缺失为 `N/A`，不自动重算），点击股票行查看价格图。
结果表还从 `data/universe/ticker_metadata.csv` 动态显示 Sector / Industry；每日 signal
邮件显示 Industry。Company metadata 仅用于展示，不参与 signal generation。
CSV 需要 `session`（或 `date`）及 `ticker`；缺少 `strategy_id` 时使用文件名。
图表显示本地 Adjusted Close，默认视窗为信号日前 3 个月至后 1 个月，
可缩放范围为前 2 年至后 1 年，并裁剪到可用价格边界。

The UI is local-only and reads local CSV/market data.
价格沿用 `data/processed/prices/` 的本地 manifest 与 parquet，缺失时提示，不自动同步。

Sidebar 顶部可切换 **Stock Search**：无需 Signal CSV，输入本地保留的任意 ticker 和
历史日期，点击 **Search** 或按 Enter，查看精确交易日 snapshot、价格/成交量图表及
Historical Price Data。默认日期取本地 marketData manifest 的最新 session；图表默认
显示前一年至查询日。两个模式分别保留输入及研究状态，搜索不会修改 Notebook。
日期规则、缓存、缺失数据及未来 RPS 历史曲线扩展点见 [Stock Search 文档](docs/stock-search.md)。
图表下方的 **Evaluate Signals** 可诊断全部已注册策略，展开查看 AND/OR 条件、
阈值差距、阻塞原因和数据缺失；Core 不要求市值，结果仅在按钮触发时计算。

Ticker 表还动态显示 **40D DD / 40D Gain / 120D DD / 120D Gain**：以信号当日原始
Close 为基准，读取之后最多 40/120 个可用 ticker 交易日的 Low 最小值与 High 最大值，
计算相对涨跌幅；不包含信号当天，也不是 peak-to-trough 回撤。不足窗口时使用已有数据，
无后续价格或缺少当日 Close 时显示 `N/A`。这些指标不写入 signal CSV，价格更新后缓存自动失效。
所有策略共用 `forward_performance.calculate_forward_performance_for_signals()`；
单笔查询使用 `calculate_signal_forward_performance(ticker, signal_date)`。

更新 Universe 后可手动刷新并 review、commit company metadata：

```bash
uv run python -m momentum_screener.company_metadata refresh --force
```

该命令使用当前 Universe 和 Yahoo Finance 的原始 Sector / Industry 分类；daily workflow
不会自动刷新 metadata。删除或修改 metadata CSV 不会改变任何策略选择结果。

## Historical Signals

Historical Screening Engine 支持任意自然日闭区间 `[start_date, end_date]`，批量回放
Monthly Reversal 6.2 和顺向火车2，自动处理交易日和 warmup。
输出是可删除重建的 derived signal store（legacy 默认 `data/signals/`，Full Rebuild 后按
`data/signals/_generations/<rebuild_id>/` 隔离），包含匹配股票完整
diagnostics 及零匹配日期 coverage；它不模拟交易或计算策略绩效。

```bash
uv run python -m momentum_screener.historical_screening \
  --start-date 2026-08-01 --end-date latest

# 只运行一个策略，并使用另一个本地 store
uv run python -m momentum_screener.historical_screening \
  --start-date 2024-06-01 --end-date 2025-03-31 \
  --strategy trend_reacceleration --output-store /tmp/historical-signals
```

第一阶段每次重算并安全替换请求区间。通过 `get_signal_calendar`、
`get_signals_for_date`、`get_signal_detail` 查询结果，无需实时重跑策略。
数据语义为 `retrospective_latest_data`，并非严格 point-in-time backtest。
完整合约、存储 schema 与阶段规划见 [Historical Signals 设计](docs/historical-signals-design.md)。

### Blue Diamond / 蓝色钻石

`blue_diamond` v1.0 使用 RPS20/50、受控回撤、MA20 附近的强均线结构和长期趋势，
每个满足条件的交易日都产生信号。技术形态仅使用 adjusted OHLC；turnover 使用
`raw_close * volume / market_cap`。RPS 优先复用本地持久化数据，MarketCap 必须按
`date,ticker` exact join，不用零或相邻日期填补缺失。

只有显式选择蓝色钻石才读取 MarketCap；未指定策略时仍运行原有两个策略。
研究/回测 API 的 `apply_turnover_filter=True` 默认保留原策略：turnover 缺失时不通过筛选；
设为 `False` 只取消 turnover 的资格条件，仍计算并输出可用的 turnover。Production daily
对蓝色钻石和每日观察选股3显式使用 `False`，因此 MarketCap 缺失不会改变入选结果。

```bash
uv run python -m momentum_screener.historical_screening \
  --start-date 2026-09-04 --end-date 2026-09-04 \
  --strategy blue_diamond \
  --market-cap-root data/processed/market_cap \
  --export-csv /home/gooder/momentum-screener-research/2026-09-04_blue_diamond_signals.csv
```

`--export-csv` 是通用导出入口，保留所选策略在本次区间内的全部 signal diagnostics；
只替换指定 CSV。Python 也可调用 `signal_store.export_signal_csv()`。
UI 点击 **Load Signals** 后，CSV 中的 `blue_diamond` 自动进入 Strategies pills，
多选仍为 ticker 交集；零信号日期保留在 store coverage，CSV 不伪造 signal 行。

## Daily research datasets

默认持久化 RPS horizons 为 **20 / 50 / 120 / 250**（`rps_v2`），计算、wide schema 与校验
从同一配置生成。旧 `rpsData` 需要一次性迁移，保留既有指标，仅补算缺少的 horizon。
新增独立的 **point-in-time daily market-cap snapshot**：每日查询当前 active Universe，按成功 price session
保存到 `data/processed/market_cap/`，并通过 `marketCapData` Release 保留历史；缺失值显式报告。
每日仅刷新真实对应的当前 settled session，同日重试保留已经取得的有效值；今天的市值不会
改写日期后填入过去缺失的 snapshot。历史允许保留已退出股票，新加入股票没有历史观察时保持 NaN。
[迁移命令与 MarketCap bootstrap](docs/github-actions-data-bootstrap.md#existing-rps_v1-one-time-migration-before-enabling-daily-jobs)。

## Universe Full Rebuild

最新 Top N 合格候选（默认 2000）与有效证券目录中仍存在的旧 ticker 合并，再移除手动排除项；最终数量可超过 2000。无需人工确认改名、转板或退市证明。

```bash
uv run python -m momentum_screener.rebuild full --target-size 2000
# 失败续传，或继续已有 plan：
uv run python -m momentum_screener.rebuild full --rebuild-id <rebuild_id>
```

在独立 staging 重新下载 2016 年以来全部可用 Prices、重算历史 RPS、批量生成四个策略及两个 core 版本的历史 Signals/streak，并更新 metadata、验收。可用 `--start` 修改起点。本地构建无需完整旧数据、连接 GitHub 或暂停 Actions，不覆盖正式数据、不发邮件。

完成后显式 `activate --confirm` 切换本地；`publish --confirm` 才发布 Release。MarketCap、旧研究文件和邮件防重标记保留。结果检查、Git/Release 发布、daily 恢复及回滚步骤见 [操作指南](docs/full-rebuild.md)。历史排名使用当前股票池，接受 survivorship bias。
