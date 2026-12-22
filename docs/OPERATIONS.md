# 操作指南

适用于 Windows 本地演示与开发。目标：在干净环境下复现「依赖安装 → 数据库 → API →（可选）前端 → 测试」。

---

## 0. 前置条件

| 组件 | 用途 |
|------|------|
| Python 3.12 | 后端（见 `.python-version`） |
| [uv](https://github.com/astral-sh/uv) | 依赖与虚拟环境 |
| Docker Desktop | PostgreSQL + 沙箱镜像 `python:3.12-slim` |
| Ollama（推荐演示） | 本地 LLM；或改用 DashScope（需自备 Key） |
| Node.js 22+ / pnpm 12 | 仅在需要前端工作台时 |

---

## 1. 克隆后首次配置

```powershell
uv sync
Copy-Item .env.example .env
```

编辑 `.env`（**不要提交**）：

1. 生成平台 API Key：

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

写入 `AGENTFORGE_API_KEY`（以及可选的 `AGENTFORGE_APPROVAL_ADMIN_API_KEY`）。

2. 默认使用本地 Ollama：

- `AGENTFORGE_LLM_PROVIDER=ollama`
- `AGENTFORGE_LLM_MODEL` / `AGENTFORGE_TARGET_MODEL_NAME` 与本机已拉取模型一致

3. 若改用 DashScope：按 `.env.example` 中注释切换 `PROVIDER` / `BASE_URL` / `API_KEY`。

---

## 2. 数据库

```powershell
docker compose up -d postgres
uv run alembic upgrade head
```

默认连接串与 `docker-compose.yml` 一致（本地开发密码，非生产密钥）。

可选隔离测试库脚本：`scripts/setup_postgres_test_db.ps1`。

---

## 3. 启动后端

```powershell
uv run uvicorn backend.app.main:app --reload
```

| 检查项 | URL |
|--------|-----|
| Health | http://127.0.0.1:8000/health |
| OpenAPI | http://127.0.0.1:8000/docs |

受保护接口需请求头：

```text
X-AgentForge-API-Key: <与 .env 中 AGENTFORGE_API_KEY 相同>
```

主路径：`POST /api/v1/agent-builds/v2`。

---

## 4. 启动前端（可选）

```powershell
cd frontend
Copy-Item .env.local.example .env.local
# 将 AGENTFORGE_BACKEND_API_KEY 设为与后端 AGENTFORGE_API_KEY 相同
pnpm install --frozen-lockfile
pnpm dev
```

工作台：http://localhost:3000  

细节见 [frontend/README.md](../frontend/README.md)。

---

## 5. 跑通一次 V2 构建前的检查

```powershell
docker pull python:3.12-slim
# Ollama 已拉取 TARGET 模型，例如：
# ollama pull qwen3:4b-instruct
```

沙箱内 `requires_model=true` 的用例走 **ModelGateway** 确定性 Mock，不依赖外网云厂商；但平台规划/codegen 阶段仍需要可用的 `AGENTFORGE_LLM_*`。

---

## 6. 测试与静态检查

```powershell
# 后端
uv run pytest -q
uv run ruff check .

# 前端（在 frontend/）
pnpm typecheck
pnpm lint
```

冒烟：

```powershell
uv run python scripts/smoke_test_ollama.py
uv run python scripts/smoke_test_planner.py
.\scripts\verify.ps1
```

---

## 7. 常见问题

| 现象 | 排查 |
|------|------|
| 401 / API key | 请求头与 `.env` 是否一致；前端 `.env.local` 是否同步 |
| DB 连不上 | `docker compose ps`；端口 5432 是否被占用 |
| 沙箱失败 | 是否已 `docker pull python:3.12-slim`；Docker 是否在运行 |
| LLM 假死 / token 长时间不动 | 先确认是云端请求挂起：默认超时约 180s，到期应失败或重试。可调 `AGENTFORGE_LLM_TIMEOUT_SECONDS`（过短易误杀慢请求，过长会假死很久）；查 DashScope 控制台限流；卡住则重启后端并新开构建 |
| LLM 超时（请求明确报 timeout） | 适当提高 `AGENTFORGE_LLM_TIMEOUT_SECONDS`；或换更小/本地模型做演示 |
| DashScope 校验失败 | `BASE_URL` 必须是官方 `compatible-mode/v1` HTTPS 端点 |
| 前端代理失败 | `AGENTFORGE_BACKEND_URL` 是否从 Next 进程可达（容器场景勿写死 `127.0.0.1`） |

---

## 8. 公开 / 演示仓库自检

- [ ] 无真实 `.env`、无云厂商 Key
- [ ] 分支名为英文短名（公开展示仓建议仅保留 `main`）
- [ ] 已纳入 `backend/`、`frontend/`、`docs/`、`.env.example`、`docker-compose.yml`
- [ ] 未纳入 `_local_archive/`、`build_outputs/` 大文件、`*.zip`、本地私密材料
