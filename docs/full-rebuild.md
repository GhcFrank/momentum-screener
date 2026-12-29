# Universe Full Rebuild 操作指南

本项目保留两种独立操作：每日 Actions 对当前 active Universe 增量更新；用户手动、通常每季度执行一次 Full Rebuild。每日 workflow 不会发现新股票或执行全量重建。

Discovery Target Size 默认 2000，可用 `plan --target-size` 调整；最终股票池没有 2000 只的固定上限：

```text
active = (旧 Universe ∪ 最新 Top N 合格候选)
         − 有证据确认退市的股票 − exclude_tickers.txt
```

仍上市的旧股票即使跌出 Top N 也保留。市值缺失、Yahoo 请求失败、临时停牌或一次 symbol directory 缺失均不能单独证明退市。证券类型过滤继续使用现有规则；不确定上市状态和 ticker rename/reuse/merger 会进入人工复核。保留股票无法取得新市值时，CSV 明确标记 `stale` 或 `missing`；`candidate_rank` 与最终 active Universe 的 `market_cap_rank` 分开记录。

## 数据与兼容性

- 每次重建从 2016-01-01 开始重新下载最终股票池的全部可用 Prices，并统一重算 RPS20/50/120/250。整次运行使用 plan 冻结的、满足 settlement 规则的已完成交易日。
- IPO 晚于起始日时从实际可用行情开始；所有历史 RPS session 仍包含本次完整股票池，历史不足沿用 `INVALID_RPS` 和 return 缺失语义，排名公式、lookback 和 ties 处理不变。
- Prices/RPS 使用相同的 `rebuild_id` 和排序后 ticker membership hash。每日增量更新保留该 ID；即使股票池不变，下一次重建仍产生新 ID。旧的顺序敏感 hash、无 ID 数据在第一次正式重建之前继续按 legacy 规则校验，不修改旧 manifest 来冒充新格式。
- MarketCap 是独立的历史观察库。重建保留已有文件和退出股票的历史数据，新股票缺少的历史市值保持 NaN；每日只查询当前 active Universe。今天取得的市值只属于今天对应的 settled session，不回填过去缺失日期。同一天重试失败不会删除此前成功值，MarketCap 不要求具有 Prices/RPS 的 `rebuild_id`。
- Metadata 默认补齐新增/缺失 Sector、Industry，保留已有有效值；`run --force-metadata` 显式刷新全部。请求失败不以空值覆盖旧值，coverage/failures 记录在报告中。Metadata 缺失不改变策略选股规则。
- 四个 production Signal 和 experimental variants 的公式、阈值、turnover 计算保持不变。全量重建默认不重新生成全部历史 Signal CSV。

重建后的历史 RPS 使用本次最新股票池统一排名，因此历史 RPS 和重新生成的 Signal 可能变化。这是 **retrospective latest-universe research**，存在 **survivorship bias**，不属于严格的 point-in-time historical backtest。

## 首次运行与以后每次重建

以下为需要人工执行的完整流程；开发和测试不会替用户执行这些生产操作。示例使用默认仓库和 `data` 目录。先 review 当前源码与工作区，保存或提交既有工作；将本次代码、测试、文档及 workflow 更新按自己的 Git 流程部署到 daily workflow 使用的分支。

```bash
cd /home/gooder/momentum-screener
uv sync
git status --short
rebuild_repository=GhcFrank/momentum-screener
```

CLI 读取已有 `GITHUB_TOKEN` 或 `GH_TOKEN`。正式发布所用 token 需要相应仓库权限；不要把 token 写入 plan、文档或 Git。

### 1. 暂停每日任务并恢复完整基准

建议从 plan 到发布验收的整个窗口暂停 daily workflow，避免重建期间正式数据推进。

```bash
gh workflow disable update-daily-prices.yml --repo "$rebuild_repository"
gh run list --workflow update-daily-prices.yml --repo "$rebuild_repository" --limit 100
```

确认没有正在运行、排队或等待的该 workflow 任务。禁用 workflow 不会停止已存在的任务；等待它们结束，或人工处理后再继续。重建 CLI 会核对 workflow 为 `disabled_manually` 且没有 active run，但不会替用户暂停、恢复或触发 Actions。

使用与 Git 中当前 Universe/identity 匹配的完整 Release 基准，不能只拉最近一年或 550 个 session：

```bash
uv run python -m momentum_screener.release_storage pull \
  --repository "$rebuild_repository" --release-tag marketData --force
uv run python -m momentum_screener.rps_release_storage pull \
  --repository "$rebuild_repository" --release-tag rpsData
uv run python -m momentum_screener.market_cap_release_storage pull \
  --repository "$rebuild_repository" --release-tag marketCapData
```

这组命令适用于当前无 `rebuild_id` 的 legacy identity，也适用于以后已重建的 identity。当前已有的 `marketCapData` 继续使用，无需删除、重新建 tag 或重新 bootstrap。

### 2. 生成并复核冻结计划

```bash
uv run python -m momentum_screener.rebuild plan --target-size 2000
```

记录输出中的 `rebuild_id`、`target_session`、旧/新 hash 及数量变化，把实际输出 ID 填入后续命令：

```bash
rebuild_id='替换为 plan 输出的 rebuild_id'
```

全部候选发现及计划文件写入独立 `data/rebuild/$rebuild_id/`。Plan 不修改正式 Universe、其 review/metadata、三份正式数据或远端 Release。复核以下文件：

| 路径（相对本次 rebuild 目录） | 用途 |
| --- | --- |
| `plan/rebuild_plan.json` | 不可变计划、共享 ID、目标 session、正式基准及文件指纹 |
| `plan/new_universe.csv` | 最终 active Universe、候选排名及市值状态 |
| `plan/added_tickers.csv` | 新增 ticker |
| `plan/removed_tickers.csv` | 移除 ticker 及依据 |
| `plan/retained_tickers.csv` | 保留 ticker |
| `plan/review_required.csv` | 上市/证券身份/市值待复核项；关注 `blocking` |
| `plan/discovery/` | 原始候选、过滤审计及 symbol directory 证据 |

退市和证券身份确认文件是 JSON 数组，例如：

```json
[
  {
    "ticker": "EXAMPLE",
    "status": "confirmed_delisted",
    "source_url": "https://example.com/official-delisting-notice",
    "confirmed_at": "2026-12-29T10:00:00-05:00",
    "reason": "人工核实的退市公告及生效事实"
  }
]
```

同一证券的身份确认使用同样字段，将 `status` 改为 `same_security`，并提供支持结论的实际来源。以上只是格式示例，不是可采用的退市证据。存在 blocking review 时，先完成复核，再通过参数生成**新计划**：

```bash
uv run python -m momentum_screener.rebuild plan --target-size 2000 \
  --confirmed-delistings /path/to/confirmed-delistings.json \
  --identity-decisions /path/to/identity-decisions.json
```

人工排除仍通过正式 `data/universe/exclude_tickers.txt` 提供，应在生成新 plan 前完成。大规模移除默认阻断，只有核实证据和排除名单后，才对新 plan 显式传入 `--allow-large-removal`。不要手改已冻结的 plan、staging Universe 或下载批次指纹。

### 3. 构建、断点续传与验收

```bash
uv run python -m momentum_screener.rebuild run --rebuild-id "$rebuild_id"
uv run python -m momentum_screener.rebuild validate --rebuild-id "$rebuild_id"
```

`run` 使用该计划，不重新发现股票。需要时可在最初运行选择 `--batch-size` 或 `--force-metadata`；恢复下载时保持相同 ID、计划和 batch 参数。成功校验的下载批次可续用，其他重建或顺序不匹配的 staging 不会复用。

Prices 下载、RPS 全量计算和 metadata 更新只写本次 staging。失败时保留工作目录并重跑相同 `run --rebuild-id`，随后重新 `validate`。查看 `prices/ticker_coverage.csv`、`prices/download_failures.csv`、`reports/history_coverage.json` 和 `reports/metadata.json`；正常 IPO 短历史与失败、无行情、校验失败分别报告。无法确认历史完整性时会停止，不能忽略失败后发布。

较短历史会使用 Yahoo 的 first-trade metadata 辅助区分正常上市历史与截断响应；无法取得可靠起点时停止验收。确认截断的响应和对应下载 batch 保存在 `quarantine/`，相同 ID 重跑时仅重新下载受影响 batch。尚未生成完整 Prices 目录的下载失败，可查看 `price-downloads/*/ticker_coverage.csv`、`download_failures.csv` 和 `run_state.json` 中的逐 ticker 状态、错误类型及重试次数。

构建摘要为 `reports/rebuild_summary.json`；验收报告为 `reports/validation.json`，邮件预览为 `reports/email-preview.txt`。验收检查完整年度资产的 schema、SHA-256、大小、行数、OHLC、重复键及日期范围；核对每个交易日 RPS 的完整实际股票池、Prices/RPS generation、冻结终点；对各年度及最新 session 独立重算完整横截面 spot check，并 dry-run 四个 production Signal 和邮件渲染。不会联系 SMTP。检查通过后任何 staging 变化都会使验收失效。

### 4. 预览并确认本地切换

```bash
uv run python -m momentum_screener.rebuild activate \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --dry-run
uv run python -m momentum_screener.rebuild activate \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --confirm
```

没有 `--confirm` 时只预览。确认前再次验收 staging、核对正式本地基准，并只读检查三份远端数据仍与计划基准一致、目标没有落后、workflow 已暂停。确认后切换正式 Universe/identity/metadata、Prices、RPS；旧数据进入 `data/archive/`，MarketCap 保持原样。`data/rebuild/activation.json` 记录切换状态，未完成状态会阻断每日更新和数据读取。

Review 正式 `data/universe/` 的差异，将新 `universe.csv`、`dataset_identity.json`、`ticker_metadata.csv` 以及本次实际生成/更新的审计报告和 `review/` 按自己的 Git 流程 commit、push 到 daily workflow 使用的分支。确保代码和该 generation 的 Universe identity 一起可见，再发布数据。不要提交 `data/rebuild/`、`data/archive/`、`data/processed/`、下载 staging 或远端备份；不要用批量 Git 命令混入无关工作。

### 5. 预览、发布与恢复 daily

```bash
uv run python -m momentum_screener.rebuild publish \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --dry-run
uv run python -m momentum_screener.rebuild publish \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --confirm
uv run python -m momentum_screener.rebuild check-readiness \
  --repository "$rebuild_repository" --verify-assets
```

预览会读取远端并显示待替换资产；只有 `--confirm` 才写 Release。正式发布保留原 `marketData`、`rpsData`、`marketCapData` tag，通过发布锁、备份和 journal 管理跨数据集窗口。Prices/RPS 的受管资产更新后才提交各自 manifest，所有验证通过后才写完成标记 `rebuild-publication.json`。MarketCap 基准参与一致性检查，历史资产不重建或覆盖；每日邮件/session markers 也保留。

GitHub 不提供跨 Release 的原子切换；整个窗口保持 daily 暂停，也不要并行运行其他 publisher。预留新 staging、本地 archive 和 `remote_backup/` 所需磁盘空间，不能在发布或恢复中途清理它们。

`check-readiness` 核对远端 Prices/RPS、Git 当前 Universe identity、资产大小和完成标记；`--verify-assets` 还会在 GitHub 缺少 digest 时下载并核对 SHA-256。每日 workflow 使用较轻量的默认门禁，正常 pull 仍验证下载资产的 SHA。必须通过后再人工恢复，并确认默认分支确实包含相同 identity：

```bash
gh workflow enable update-daily-prices.yml --repo "$rebuild_repository"
gh workflow run update-daily-prices.yml --repo "$rebuild_repository"
```

观察第一次正常 daily run。新 Prices/RPS 的 `rebuild_id` 在每日增量更新中不变；既有当天已发送邮件标记继续有效，不因重建而再次发送当天邮件。不要删除标记来强制重发。

以后每次季度重建都从第 1 步开始，生成全新 ID；即使 membership 相同，也不能复用前一代的价格下载 staging 或 RPS。

## 失败恢复与回滚

- **Plan 后正式基准发生变化**：停止使用旧计划，重新完整同步并 review，然后生成新计划。不要改写旧计划的 hash、目标日期或 baseline 来绕过检查。长时间重建的 frozen target 也可能已落后；如果正式远端已推进，需新 plan，不能覆盖较新数据。
- **Run/validate 失败**：保留本次目录、查看报告，解决数据问题后以相同 ID 重试。blocking 身份决定或股票池需变化时，带证据生成新计划。
- **Activate 中断**：保持 daily 暂停。相同 `activate --confirm` 能先恢复中断事务再重新切换，也可按下面步骤显式本地 rollback。未知并发修改或损坏备份会阻断恢复，不能手动删除 marker 绕过。
- **Publish 部分失败**：保持 daily 暂停，保留 `data/rebuild/$rebuild_id/publication_journal.json` 与 `remote_backup/`，再次运行同 ID 的 `publish --dry-run`、`publish --confirm`。journal 记录 DELETE/POST 前的意图和完成情况，可处理资产替换中断；不能删除 journal 或另开发布覆盖不明远端状态。

需要退回旧数据时，先暂停 workflow 并确认没有 active run，再预览和确认本地恢复：

```bash
uv run python -m momentum_screener.rebuild rollback --rebuild-id "$rebuild_id" --dry-run
uv run python -m momentum_screener.rebuild rollback --rebuild-id "$rebuild_id" --confirm
```

本地 rollback 使用保留的 archive，恢复旧正式文件，不删除旧研究或手动记录。随后 review 并通过 Git 恢复旧 Universe/sidecar/metadata/audit 的一致状态；第一次重建退回 legacy 时，旧状态可能没有 `dataset_identity.json`，需要在 Git 中一并移除本次新增 sidecar。

若已经开始远端发布，再恢复远端：

```bash
uv run python -m momentum_screener.rebuild rollback-publication \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --dry-run
uv run python -m momentum_screener.rebuild rollback-publication \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --confirm
uv run python -m momentum_screener.rebuild check-readiness \
  --repository "$rebuild_repository"
```

远端恢复使用本次已验证备份，保留 MarketCap 和邮件 markers。若从未开始 publish，没有 publication journal，则无需 `rollback-publication`。待本地、Git 和远端旧 identity 对齐、readiness 通过后再人工 enable/manual run。已回滚的发布计划不能继续正向发布，应创建新计划。保留 archive 和 remote backup，直至人工确认后续运行稳定。

## 历史研究与缓存

已有历史 Signal CSV、Notebook、手工交易及邮件记录不会自动删除或覆盖。新 generation 的 derived signals/streak 位于 `data/signals/_generations/<rebuild_id>/`；旧 legacy store 保留在原目录。RPS/UI 缓存指纹携带 generation；不匹配或不完整的 RPS 横截面整组重算或报错，不能拼接旧排名。

新 generation 的 Daily Signal Streak 只使用本代保存的信号或用新 Prices/RPS 重算的临时上下文，无法确定时显示 N/A，不从上一代续接。需要更新历史研究时，另行运行现有 CLI，例如：

```bash
uv run python -m momentum_screener.historical_screening \
  --start-date 2024-01-01 --end-date latest \
  --export-csv /path/to/research/new-generation-signals.csv
```

指定新的导出文件，保留原 CSV 作为旧研究结果。存储、UI、Notebook 的原有读取和导出入口继续可用。

所有 rebuild 子命令支持 `--data-root`（默认 `data`）；自定义根目录时，每一步以及三份初始 pull 的本地路径参数都要指向同一套目录。除 `plan`、`check-readiness` 外均支持 `--rebuild-id`，有多个计划时必须显式指定。`activate/publish/rollback/rollback-publication` 的 `--dry-run` 与 `--confirm` 互斥，省略二者仍是预览；CLI 不自动 commit、push 或更改 workflow 开关。
