# 项目结构

AgentForge 是「平台代码 + 可选工作台」的单体仓库：后端负责自主研发流水线与沙箱验收，前端可选地提交任务并展示进度。

```text
AgentForge/
├── backend/                 # FastAPI 平台后端（核心）
│   ├── app/
│   │   ├── agents/          # 规划 / 架构 / 生成 / LangGraph 编排
│   │   ├── api/             # HTTP 路由与 API Key 门禁
│   │   ├── core/            # 配置（AGENTFORGE_*）
│   │   ├── db/              # SQLAlchemy session / base
│   │   ├── llm/             # Ollama / DashScope 等适配与路由
│   │   ├── models/          # ORM 模型
│   │   ├── repositories/    # 数据访问
│   │   ├── sandbox/         # Docker 沙箱、断言、ModelGateway
│   │   ├── schemas/         # Pydantic：AgentSpec / ProjectPlan / AcceptancePlan…
│   │   ├── services/        # 应用服务（含 V2 build）
│   │   └── tools/           # 平台侧工具与审计相关能力
│   └── tests/               # 平台回归（pytest，约 1800+～2000+）
├── frontend/                # Next.js 工作台（可选）
│   └── src/
│       ├── app/             # App Router 页面与 Route Handlers
│       ├── components/      # UI / brand / providers
│       ├── features/        # 构建状态等业务组件
│       └── lib/             # 服务端代理客户端、常量
├── migrations/              # Alembic 迁移
├── docs/                    # 结构 / 操作 / 发行说明
├── examples/                # 示例 Agent 规格等
├── scripts/                 # 冒烟与本地辅助脚本
├── docker-compose.yml       # 本地 PostgreSQL
├── pyproject.toml           # Python 依赖（uv）
├── .env.example             # 环境变量模板（无密钥）
└── README.md
```

本地目录 `_local_archive/`、`build_outputs/`、`.venv/`、`.env` 等不在产品交付范围内，已被 `.gitignore` 排除。

---

## 后端模块怎么读

| 路径 | 职责 |
|------|------|
| `agents/planner/` | 需求理解与计划；含语义评审 |
| `agents/architect/` | 工具/能力编目与规格侧架构决策 |
| `agents/generator/` | ProjectPlan、AcceptancePlan、按文件 codegen、有界 repair |
| `agents/graph.py` / `nodes.py` / `orchestrator.py` | 多阶段流水线编排 |
| `services/agent_build_v2_service.py` | V2 构建主入口与状态推进 |
| `sandbox/` | 依赖安装、测试执行、客观断言、Mock 模型网关 |
| `api/routes/agent_builds_v2.py` | 对外 V2 HTTP API |

一次 V2 构建的阶段顺序（与 README 一致）：

`preflight → design → project_planning → acceptance_planning → acceptance_review → codegen → testing_and_repair → acceptance → export`

---

## 前端模块怎么读

| 路径 | 职责 |
|------|------|
| `src/app/workspace/` | 工作台：提交需求、任务详情、历史 |
| `src/app/api/builds/` | Next.js 服务端代理（密钥不进浏览器） |
| `src/features/builds/` | 构建状态展示 |
| `src/lib/api/` | 前后端通信封装 |

前端不执行沙箱，也不持有云厂商 LLM Key；只转发带 `AGENTFORGE_BACKEND_API_KEY` 的平台请求。

---

## 数据与产物

| 位置 | 说明 |
|------|------|
| PostgreSQL（compose） | 应用持久化：规格、构建元数据等 |
| `build_outputs/`（本地） | 检查点 / 生成工程 / 报告；默认忽略，勿提交大体积产物 |
| 交付 ZIP | 经 V2 `download` 接口导出；目标工程可脱离平台运行 |

---

## 测试布局

- 平台契约：`backend/tests/`（`uv run pytest`）
- 前端静态检查：`frontend` 下 `pnpm typecheck` / `pnpm lint`
- 冒烟辅助：`scripts/smoke_test_*.py`、`scripts/verify.ps1`
