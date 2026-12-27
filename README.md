# Jun-commerce

跨境电商多模块业务与智能决策平台，覆盖 **选品调研、供应链计划、利润与对账、广告与经营、客服退货合规** 五大核心业务域及 **V2 跨模块智能采购规划**。

平台采用 DDD 四层与六边形（Ports & Adapters）架构，坚持 **确定性业务内核优先**：公式计算、汇率换算、风控拦截、审批状态机与对账口径全部收口在 `domain/` 纯内核中，大语言模型仅承担意图理解、假设生成与表达组织，默认离线金样（`data/golden/`）即可完整复算与演示。

---

## 核心业务功能

### 1. 选品调研（Product Research）
- **9 步调研流水线**：串联市场规模、趋势判断、竞品分析、评论痛点、关键词机会、1688/Alibaba 寻源、成本利润测算、五维综合评分与结构化调研报告。
- **确定性早停与降级**：趋势下行或利润率低于目标阈值（默认 25%）时提前终止；外部采集失败自动降级并标注 `Low` 置信度与原因，所有结论均附来源、证据、置信度与数据更新时间。
- **在线采集与缓存**：内置 6 小时 TTL 内存缓存，支持离线金样与在线 HTTP 采集适配器无感切换。

### 2. 供应链计划与控制面（Supply Chain & Control Plane）
- **补货与遇阻即停**：基于自然销量窗口、可用库存、去重且已确认的在途抵扣与整箱/MOQ 规则计算净缺口与建议补货量；遇到缺销量、负库存、整箱异常、预算冲突、幂等冲突或无合规供应商时立即停止，绝不擅自减量或编造数值。
- **供应商评分与采购闭环**：硬过滤合规供应商后按 `40/30/20/10` 归一化评分；支持端到端运行、检查点恢复、到货跟踪、三级自治模式与多版本策略回滚复算。
- **确定性控制面安全**：所有写操作统一经过 `ControlPlane`，付款动作（`PAYMENT`）永久拒绝，不可撤销采购单（`PO`）强制走 `DRAFT → PENDING → APPROVED → EXECUTED` 审批状态机，全链路幂等键防重复下单，每条动作账本盖章策略版本。

### 3. 利润与对账（Profit & Reconciliation）
- **高精度账务与汇率纪律**：全流程金额使用 `int` 分币与 `Decimal` 定点数（禁用 `float`）；固定 `1 USD = rate CNY` 汇率方向，强校验 `fx_source` 与 `fx_date`，缺失即停，历史订单锁定原汇率。
- **利润桥、多 SKU 聚合与对账**：提供扣费范围表与利润桥分解、多 SKU 先汇总金额再求贡献率、平台账单差异对账与费用争议证据核验、退款回转与敏感性分析，月末回刷保留 `caliber_version` / `business_date` / `as_of` 不静默覆盖旧结论。

### 4. 广告与经营（Ads & Operations）
- **同口径加权漏斗**：严格按同币种、同归因窗口（7 天 / 14 天分开）分组加权聚合（先加金额再相除，禁用行均值 ACOS），缺币种/归因窗口即阻断，零分母返回 `None`。
- **诊断、联防决策与实验单**：支持保持原筛选条件的异常下钻、盈亏平衡线测算、广告-库存联合决策卡、品牌词分离与搜索词审核；单变量实验单必含停止线、预算上限、负责人与回退动作，**仅产出建议单，绝不自动修改外部广告竞价或预算**。

### 5. 客服、退货与合规知识（Service & Compliance）
- **RMA 售后与根因分析**：完整跟踪 `申请 → 授权 → 收货 → 检验 → 处置`，分离统计退货四数字（申请数 / 实收件数 / 退款金额 / 关闭工单数），支持低样本置信度提示与服装尺码取证卡。
- **BR-007 规则守门与双路检索**：仅生效且 `status == "published"` 的适用规则可参与回答；支持精确标识符 + 向量/BM25（PostgreSQL + pgvector）双路 RRF 融合、服务端角色权限过滤、并发限流（2 并发 / 超时 429）与多规则冲突截断前拦截。
- **安全红线与合规护栏**：客户消息隔离为纯数据段防提示注入；3C 发热/冒烟/过热/爆炸等安全信号绕过知识缺失直接升级产品安全负责人；草稿强制串行经过引用核验、退款回执/承诺边界校验、出站隐私脱敏与多语言事实守恒；内置 6 类 18 条客服 SFT 基准评测套件与隔离式本地模型适配器。

### 6. V2 跨模块智能采购规划（Procurement V2）
- **目标理解与口径确认**：提取预测周期、采购预算上限、币种、保障优先级与利润指标，口径缺失、外币不支持或存在冲突时在分配前进入澄清，未核验上下文零外发模型。
- **跨模块追查与多方案仿真**：联动库存、在途、毛利、广告与促销证据，销量突增时触发只读追查并对比「延续近期销量」与「促销回落」两种假设；结合交期与到货时间线测算实际履约与可保障利润，按实际模拟结果择优推荐。
- **约束校验与零下单边界**：复核采购价、MOQ、整箱约束、合规供应商与跨批次预算合计，整箱超预算自动重规划，无解时列出冲突约束；**规划只产出方案，绝不自动下单或付款**。

### 7. 账号权限与统一工作台
- **三类账号分离**：区分业务账号（按功能码细粒度人工授权）、管理员账号（账号与授权管理）与维护员账号（系统配置与策略回滚），API 统一支持 Bearer 会话令牌与传统 `X-API-Key` 角色隔离。
- **多端交互**：内置 Streamlit 多页业务工作台（含 Plotly 可视化图表）、FastAPI REST/SSE 接口与 `jun-commerce` CLI 工具。

---

## 快速启动

环境要求：Python 3.11+（推荐 3.12），已安装 `uv`。

### 1. 安装依赖

```sh
uv sync
```

### 2. 最简启动（Streamlit 业务工作台，默认离线金样）

无需配置数据库或 API Key，在项目根目录直接运行：

```sh
uv run streamlit run src/jun_commerce/interfaces/web/app.py
```

浏览器打开 <http://127.0.0.1:8501>：
- 默认使用 **进程内离线金样** 后端，登录页会列出演示账号与对应权限，直接登录即可体验全部模块。

### 3. 前后端分离启动（FastAPI + Streamlit）

**终端 1 — 启动后端 API：**

```sh
uv run uvicorn jun_commerce.interfaces.api.app:app --host 127.0.0.1 --port 8000
```

- 健康检查：<http://127.0.0.1:8000/health>
- 接口文档：<http://127.0.0.1:8000/docs>

**终端 2 — 启动前端工作台：**

```sh
uv run streamlit run src/jun_commerce/interfaces/web/app.py
```

打开 <http://127.0.0.1:8501>，在左侧栏切换为「远程 FastAPI」，填写 `http://127.0.0.1:8000` 后登录（切换账号或后端前请先退出登录）。

> 安全约束：服务地址由工作台进程访问，仅回环地址允许 HTTP，其他地址须使用 HTTPS，地址中不得包含凭据、查询参数或片段。

### 4. CLI 命令行入口

```sh
uv run jun-commerce --help
```

---

## 目录结构

- `src/jun_commerce/domain/`：纯领域核心层（`shared/` 共享内核、`product_research/`、`supply_chain/`、`profit_reconciliation/`、`ads_operations/`、`service_compliance/`、`procurement_v2/`）
- `src/jun_commerce/application/`：应用编排、检查点恢复、LangGraph 工作流与共享控制面服务
- `src/jun_commerce/infrastructure/`：LLM、仓储（内存 / PostgreSQL + pgvector）、模拟 ERP、在线采集与知识检索适配器
- `src/jun_commerce/interfaces/`：FastAPI、CLI 与 Streamlit Web 交互层
- `data/golden/`：离线验收金样与外部化规则配置
- `tests/`：单元测试（`unit/`）、金样回归（`golden/`）、安全对抗（`security/`）与集成测试（`integration/`）

---

## 配置与日志

LLM 与 ERP 默认使用离线 stub。环境变量模板见 [.env.example](.env.example)。`get_settings()` 加载进程环境变量与可选本地 `.env`（进程环境优先）；测试可通过 `Settings(_env_file=None)` 跳过本地文件加载。启动时调用 `configure_logging(settings.log_level)`，敏感凭据与隐私字段自动脱敏，仅允许输出 `settings.safe_summary()` 中的安全摘要。

---

## Docker Compose 启动

仅启动 PostgreSQL 16 与 pgvector 时执行 `docker compose up -d postgres`。同时启动 API 与工作台时，从可信的项目根目录依次执行以下两步（第一步成功后再构建）：

```sh
uv run python scripts/docker_context.py --output /tmp/jun-commerce-docker-context
docker compose --profile app up --build
```

脚本只收集 Git 已跟踪且未被忽略的文件。新增运行时文件须先用 `git add` 纳入跟踪，再构建镜像。脚本仅收集构建元数据、校验脚本、应用源码、金样 JSON 与迁移 SQL，跳过符号链接，并生成 SHA-256 清单。构建阶段在安装依赖前核对整个上下文。清单只能检测文件变化，请保管好构建目录，勿直接使用工作区构建。每次更改源码后重新生成上下文。脚本拒绝覆盖非空目录，重复构建时可将 `DOCKER_BUILD_CONTEXT` 导出为仓库外的新目录，并将同一路径传给 `--output`。凭据仅通过环境变量提供，勿写入构建目录或命令行参数。

执行 `docker compose --profile app up --build` 时，所有宿主机端口仅绑定到 `127.0.0.1`。默认端口为 PostgreSQL `5432`、API `8000`、工作台 `8501`，可分别通过 `POSTGRES_PORT`、`API_PORT`、`WEB_PORT` 调整。首次初始化空数据卷时自动执行 `migrations/` 中的 SQL。已有卷不会自动重跑初始化脚本。默认配置仅供本地开发，避免向公网开放端口。

API 等待数据库健康，工作台等待 API 健康。工作台仍默认使用离线金样。容器内的回环地址指向容器自身，连接独立 API 容器时需填写工作台可访问、证书受信任的 HTTPS 入口。Compose 未配置 TLS 代理。

---

## 真实 PostgreSQL 与 pgvector 集成测试

仅将 `DATABASE_URL` 指向独立测试库。使用与 Compose 一致的用户、密码、数据库名和宿主机端口。未设置或为空时整组跳过。

```sh
uv run pytest tests/integration/test_pgvector_live.py -v
```

测试会执行 `migrations/001_init_schema.sql`，保留扩展、表和索引。测试数据在事务结束时回滚。覆盖 BR-007、双路召回与 RRF、截断前规则冲突、只读事务拒写，以及草稿、采购单、动作账本与退货记录的存取。

---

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

---

## 客服 SFT 评测

运行 `uv run python scripts/sft/run_eval_18.py --provider stub` 可离线复算六类共 18 条用例。默认的 `stub` 回放参考答案，18/18 表示评测流程通过，不代表模型实测成绩。

只有通过全部硬性检查且规范化后与已核验参考答案一致的回复才自动判为 `pass`。未通过硬性检查的回复判为 `fail`。通过硬性检查但与参考答案不一致的开放式回复转入 `needs_human_review`，单独统计，不计入通过数（`passed`）或失败数（`failed`）。

- 在线模式用 `--provider deepseek` 或 `--provider openai`，通过环境变量配置对应的 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。在线调用可能产生费用。
- 本地模式用 `--provider local_sft`，需安装 PyTorch 和 Transformers，设置 `CS_SFT_BASE_MODEL_PATH`。可选安装 PEFT 并设置 `CS_SFT_LORA_ADAPTER_PATH`。请勿提交 `model/` 或权重文件。

追加 `--compare-provider local_sft --format markdown` 可查看对照组相对首组的差值。默认输出 JSON 摘要，可用 `--output` 指定新文件。评测检查承诺、隐私、禁用表述及行为信号，事实完整性仍需逐条核对考察目标。

---

## CI 质量门禁

默认离线任务不设置 `DATABASE_URL`，按顺序执行以下四项。真实数据库任务单独启动 `pgvector/pgvector:pg16`，等待健康检查通过后设置测试库连接串，执行上述集成测试。

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```
