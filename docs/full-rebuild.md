# Universe Full Rebuild

每次 Full Rebuild 都使用新的股票名单，重新初始化 Prices、RPS 和历史 Signals。每日 Actions 仍然只对当前 Universe 增量更新。

```text
new_universe = (最新 Top N 合格股票 ∪ 最新有效证券目录中的旧 ticker)
               − exclude_tickers.txt
```

N 默认 2000，最终数量没有固定上限。旧 ticker 跌出 Top N、市值获取失败、改名、重组或转板都不需要人工确认；不在完整有效目录中的旧 ticker 移除。新股票继续使用已有 ADR、ETF、非普通股及交易所筛选规则。下载失败、缺少完整文件结束标记或目录明显过小，或旧池至少 100 只时超过 20% ticker 意外缺席，也会停止，不据此生成移除名单。

## 一条命令构建

在项目目录运行：

```bash
uv sync
uv run python -m momentum_screener.rebuild full --target-size 2000
```

可调整开始日期：

```bash
uv run python -m momentum_screener.rebuild full --target-size 2000 --start 2016-01-01
```

`full` 自动生成 Universe，下载全部可用历史 Prices，重算 RPS20/50/120/250，批量生成四个策略和 Blue Diamond Core、Daily Watch 3 Core 的全部历史 Signals/streak，更新公司 metadata，然后验收。策略公式和阈值不变。历史长度不足的重建 RPS 为 NaN，不补齐上市前价格；IPO 短历史和个别缺失不需要 firstTradeDate 证明。成功下载及目标交易日覆盖率均至少 97%，失败记录保留。

历史 MarketCap 只读，turnover 使用对应日期真实观测；缺失按策略原有缺失值逻辑处理，不用今天的市值回填历史。已有 MarketCap 不完整或不存在不阻止本地重建。需要更多历史市值时，可单独使用原有 MarketCap 同步流程。

所有结果写入 `data/rebuild/<rebuild_id>/`。本地构建无需旧 Prices/RPS 完整存在，无需先 pull Release、连接 GitHub 或暂停 Actions；不覆盖正式数据、不发邮件、不发布。摘要包含变更名单、价格覆盖率、RPS 行数、各策略日期范围及信号数量、验收和下一步命令。

## 计划与续传

可以先只生成计划，再通过同一 ID 完成后续步骤：

```bash
uv run python -m momentum_screener.rebuild plan --target-size 2000
uv run python -m momentum_screener.rebuild full --rebuild-id <rebuild_id>
```

失败后也执行同一条 `full --rebuild-id`。不会重复 discovery；成功批次继续复用，失败或目标交易日覆盖不足的批次重新下载。恢复时保持原 batch-size（默认值无需指定）。不要手改冻结的计划或 staging 文件；不同 rebuild 的缓存不混用。

原有分步入口仍可用：

```bash
uv run python -m momentum_screener.rebuild run --rebuild-id <rebuild_id>
uv run python -m momentum_screener.rebuild validate --rebuild-id <rebuild_id>
```

`run/full --force-metadata` 刷新全部公司信息；默认补齐缺失字段并保留已有有效值。

## 检查结果并切换本地

记录摘要给出的 `rebuild_id`，查看：

| 本次目录内路径 | 内容 |
| --- | --- |
| `plan/new_universe.csv` | 最终股票池、排名及市值状态 |
| `plan/added_tickers.csv`、`removed_tickers.csv`、`retained_tickers.csv` | 股票池变更与原因 |
| `prices/ticker_coverage.csv`、`download_failures.csv` | 行情日期范围、下载失败 |
| `reports/history_coverage.json` | 简单历史覆盖报告 |
| `reports/rebuild_summary.json`、`validation.json` | 汇总及验收结果 |
| `signals/_generations/<rebuild_id>/csv/` | 六个策略兼容现有格式的历史 CSV |

下载尚未完成时，失败报告也在 `price-downloads/*/`。验收核对 schema、SHA、OHLC、重复键、日期、股票池与 generation、完整历史 RPS、独立 RPS 抽查、Signals 文件一致性，以及最新日信号/邮件预览；不会发送通知。

```bash
rebuild_id='替换为输出的 ID'
uv run python -m momentum_screener.rebuild activate --rebuild-id "$rebuild_id" --dry-run
uv run python -m momentum_screener.rebuild activate --rebuild-id "$rebuild_id" --confirm
```

激活只操作本地，不连接 GitHub。切换前检查正式 Prices/RPS 的最新日期；如果日更已超过计划终点，会拒绝切换，需新建重建，避免日期倒退。备份期间如正式数据变化也会停止。切换事务期间每日更新和读取受原有 activation marker 保护。

正式 Universe、metadata、Prices、RPS 切换为新数据；新 Signals 安装至独立 generation 目录，Signal UI 默认读取该目录中的 CSV，Stock Research 使用新 Prices/RPS。旧 Notebook、交易和手动研究记录、Signal CSV、MarketCap 和邮件防重标记保留。旧正式数据备份在 `data/archive/`。

## 发布 GitHub Release

仅在准备正式发布时暂停 daily，并确认没有正在运行或排队的任务：

```bash
rebuild_repository=GhcFrank/momentum-screener
gh workflow disable update-daily-prices.yml --repo "$rebuild_repository"
gh run list --workflow update-daily-prices.yml --repo "$rebuild_repository" --limit 100
```

先按自己的 Git 流程审查、提交并推送本次代码及激活后的 `data/universe/`（包括 identity、metadata、审计报告），确保 daily 使用的分支包含同一代 Universe。不要提交 staging、archive 或 processed 数据。发布 CLI 使用 `GH_TOKEN` 或 `GITHUB_TOKEN`，不会替用户 commit、push 或开关 Actions。

```bash
uv run python -m momentum_screener.rebuild publish \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --dry-run
uv run python -m momentum_screener.rebuild publish \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --confirm
uv run python -m momentum_screener.rebuild check-readiness \
  --repository "$rebuild_repository" --verify-assets
```

发布保留 `marketData`、`rpsData`、`marketCapData`，替换受管 Prices/RPS；不要求新旧股票池相同，不要求本地保存完整旧 Release。发布开始时读取并备份当前远端基准，后续通过锁、journal 和 hash 检查并发变化。拒绝覆盖比计划终点更新的远端数据。MarketCap、邮件 markers 不覆盖。GitHub 跨 Release 无原子切换，因此发布和恢复期间保持 daily 暂停。

Readiness 通过，且 daily 分支已包含一致的 Universe identity 后，人工恢复：

```bash
gh workflow enable update-daily-prices.yml --repo "$rebuild_repository"
gh workflow run update-daily-prices.yml --repo "$rebuild_repository"
```

## 失败与回滚

构建或验收失败：保留目录，修复后重跑 `full --rebuild-id`。激活中断：同 ID `activate --confirm` 会先恢复中断事务，也可显式回滚：

```bash
uv run python -m momentum_screener.rebuild rollback --rebuild-id "$rebuild_id" --dry-run
uv run python -m momentum_screener.rebuild rollback --rebuild-id "$rebuild_id" --confirm
```

回滚拒绝覆盖未知的并发修改。若已开始远端发布，保持 daily 暂停，同 ID 重跑 publish 可续传；要恢复旧远端则运行：

```bash
uv run python -m momentum_screener.rebuild rollback-publication \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --dry-run
uv run python -m momentum_screener.rebuild rollback-publication \
  --rebuild-id "$rebuild_id" --repository "$rebuild_repository" --confirm
```

恢复本地与 Git 中旧 Universe/identity 后重新 check-readiness，确认一致再恢复 daily。保留 archive、remote_backup 和 journal 直至确认稳定，不手动删除未完成 marker。

所有命令支持 `--data-root`。省略 activate/publish/rollback 的 `--confirm` 时只预览。

历史 RPS 和 Signals 按本次当前股票池重算，明确接受 survivorship bias；不维护历史证券身份或 ticker migration，不作为严格的 point-in-time 回测。
