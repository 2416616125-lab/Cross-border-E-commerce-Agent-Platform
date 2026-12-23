# Jun-commerce

跨境电商多模块业务 Agent 平台，采用 DDD 四层与六边形（Ports & Adapters）架构，默认离线可复算运行。接口层调用应用层，应用层编排领域逻辑，基础设施层通过领域端口反向注入；确定性公式、风控规则与口径校验收口在 `domain/` 内核，金样数据存放在 `data/golden/`。

## 目录结构

- `src/jun_commerce/domain/`：纯领域核心层（共享内核 `shared/` 及选品调研、供应链计划、利润与对账、广告与经营、客服退货合规五大模块）
- `src/jun_commerce/application/`：应用编排、检查点恢复与共享控制面服务
- `src/jun_commerce/infrastructure/`：LLM、仓储、ERP、采集与知识检索适配器
- `src/jun_commerce/interfaces/`：API、CLI 与 Web 交互层
- `data/golden/`：离线验收金样与外部化规则配置
- `tests/`：单元测试（`unit/`）、金样回归（`golden/`）、安全对抗（`security/`）与集成测试（`integration/`）

## 快速启动

安装 `uv` 后在项目根目录执行以下命令（Python 3.11+，推荐 3.12）：

```sh
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

## 配置与日志

LLM 与 ERP 默认使用离线 stub。环境变量模板见 [.env.example](.env.example)。`get_settings()` 加载进程环境变量与可选本地 `.env`（进程环境优先）；测试可通过 `Settings(_env_file=None)` 跳过本地文件加载。启动时调用 `configure_logging(settings.log_level)`，敏感凭据与隐私字段自动脱敏，仅允许输出 `settings.safe_summary()` 中的安全摘要。
