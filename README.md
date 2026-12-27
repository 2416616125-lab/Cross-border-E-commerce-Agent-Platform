# Jun-commerce

跨境电商多模块业务平台，采用 DDD 四层与六边形（Ports & Adapters）架构，默认离线可复算运行。接口层调用应用层，应用层编排领域逻辑，基础设施层通过领域端口反向注入；确定性公式、风控规则与口径校验收口在 `domain/` 内核，金样数据存放在 `data/golden/`。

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
```

## 配置与日志

LLM 与 ERP 默认使用离线 stub。环境变量模板见 [.env.example](.env.example)。`get_settings()` 加载进程环境变量与可选本地 `.env`（进程环境优先）；测试可通过 `Settings(_env_file=None)` 跳过本地文件加载。启动时调用 `configure_logging(settings.log_level)`，敏感凭据与隐私字段自动脱敏，仅允许输出 `settings.safe_summary()` 中的安全摘要。

## 账号系统与 Streamlit 工作台

在项目根目录启动工作台，浏览器打开 <http://127.0.0.1:8501>。

```sh
uv run streamlit run src/jun_commerce/interfaces/web/app.py
```

- **进程内离线金样**为默认后端。登录页列出演示用户名，使用配套演示密码登录，无需单独启动数据库或 API。
- **远程 FastAPI** 使用服务端账号与权限。可在另一终端执行下列命令，在侧栏选择「远程 FastAPI」，填写 `http://127.0.0.1:8000` 后登录。切换账号或后端前先退出登录。

```sh
uv run uvicorn jun_commerce.interfaces.api.app:app --host 127.0.0.1 --port 8000
```

服务地址由工作台进程访问。仅回环地址允许 HTTP，其他地址须使用 HTTPS。地址中不得包含凭据、查询参数或片段。

## Docker Compose 启动

仅启动 PostgreSQL 16 与 pgvector 时执行 `docker compose up -d postgres`。同时启动 API 与工作台时，从可信的项目根目录依次执行以下两步。第一步成功后再构建。

```sh
uv run python scripts/docker_context.py --output /tmp/jun-commerce-docker-context
docker compose --profile app up --build
```

脚本只收集 Git 已跟踪且未被忽略的文件。新增运行时文件须先用 `git add` 纳入跟踪，再构建镜像。脚本仅收集构建元数据、校验脚本、应用源码、金样 JSON 与迁移 SQL，跳过符号链接，并生成 SHA-256 清单。构建阶段在安装依赖前核对整个上下文。清单只能检测文件变化，请保管好构建目录，勿直接使用工作区构建。每次更改源码后重新生成上下文。脚本拒绝覆盖非空目录，重复构建时可将 `DOCKER_BUILD_CONTEXT` 导出为仓库外的新目录，并将同一路径传给 `--output`。凭据仅通过环境变量提供，勿写入构建目录或命令行参数。

执行 `docker compose --profile app up --build` 时，所有宿主机端口仅绑定到 `127.0.0.1`。默认端口为 PostgreSQL `5432`、API `8000`、工作台 `8501`，可分别通过 `POSTGRES_PORT`、`API_PORT`、`WEB_PORT` 调整。首次初始化空数据卷时自动执行 `migrations/` 中的 SQL。已有卷不会自动重跑初始化脚本。默认配置仅供本地开发，避免向公网开放端口。

API 等待数据库健康，工作台等待 API 健康。工作台仍默认使用离线金样。容器内的回环地址指向容器自身，连接独立 API 容器时需填写工作台可访问、证书受信任的 HTTPS 入口。Compose 未配置 TLS 代理。

## 真实 PostgreSQL 与 pgvector 集成测试

仅将 `DATABASE_URL` 指向独立测试库。使用与 Compose 一致的用户、密码、数据库名和宿主机端口。未设置或为空时整组跳过。

```sh
uv run pytest tests/integration/test_pgvector_live.py -v
```

测试会执行 `migrations/001_init_schema.sql`，保留扩展、表和索引。测试数据在事务结束时回滚。覆盖 BR-007、双路召回与 RRF、截断前规则冲突、只读事务拒写，以及草稿、采购单、动作账本与退货记录的存取。

## 只读联调自检

三个检查可单独运行或组合使用。先通过本地安全配置注入所需变量。自检仅从环境变量读取凭据，禁止通过命令行参数传递凭据。`--check-database` 从 `DATABASE_URL` 读取连接串，变量未设置或为空时检查失败。`--api-url` 和 `--erp-url` 只接受不含凭据的服务基础地址。

```sh
uv run python scripts/smoke_stack.py --api-url http://127.0.0.1:8000
uv run python scripts/smoke_stack.py --check-database
uv run python scripts/smoke_stack.py --erp-url "$ERP_URL"
uv run python scripts/smoke_stack.py --api-url http://127.0.0.1:8000 \
  --check-database --erp-url "$ERP_URL"
```

- API 检查 `/health`、金样就绪状态与 `/api/v1/tools`，工具数须一致且至少为 25。
- 数据库仅在只读事务中查询 `vector` 扩展与六张表，不执行迁移。
- 模拟 ERP 仅用 GET 查询商品、库存、供应商和销售报表。预先通过环境变量 `ERP_ACCESS_TOKEN` 提供有效的只读令牌。签发令牌需要 POST，自检不会签发或刷新令牌，仅提供应用凭据无法完成检查。

脚本不跟随重定向。标准输出仅包含 JSON 汇总，例如 `{"ok":true,"checks":[{"name":"api","ok":true}]}`。全部通过返回 0，未选择检查或任一失败返回 1。

## CI 质量门禁

默认离线任务不设置 `DATABASE_URL`，按顺序执行以下四项。真实数据库任务单独启动 `pgvector/pgvector:pg16`，等待健康检查通过后设置测试库连接串，执行上述集成测试。

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

### 客服 SFT 评测

运行 `uv run python scripts/sft/run_eval_18.py --provider stub` 可离线复算六类共 18 条用例。默认的 `stub` 回放参考答案，18/18 表示评测流程通过，不代表模型实测成绩。

只有通过全部硬性检查且规范化后与已核验参考答案一致的回复才自动判为 `pass`。未通过硬性检查的回复判为 `fail`。通过硬性检查但与参考答案不一致的开放式回复转入 `needs_human_review`，单独统计，不计入通过数（`passed`）或失败数（`failed`）。

- 在线模式用 `--provider deepseek` 或 `--provider openai`，通过环境变量配置对应的 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。在线调用可能产生费用。
- 本地模式用 `--provider local_sft`，需安装 PyTorch 和 Transformers，设置 `CS_SFT_BASE_MODEL_PATH`。可选安装 PEFT 并设置 `CS_SFT_LORA_ADAPTER_PATH`。请勿提交 `model/` 或权重文件。

追加 `--compare-provider local_sft --format markdown` 可查看对照组相对首组的差值。默认输出 JSON 摘要，可用 `--output` 指定新文件。评测检查承诺、隐私、禁用表述及行为信号，事实完整性仍需逐条核对考察目标。
