# AgentForge

[English](./README.en.md) · [Demo video](https://github.com/zwx8/AgentForge/releases/tag/v0.4.0-showcase) · [License](./LICENSE)

**AI Agent 自主研发与工程化平台**：把自然语言需求，自动推进为可独立运行的 Python Agent 工程——经规划评审、客观验收契约、沙箱测试与有界修复后交付 ZIP。

> 这是面向作品集的高工程化 **研发 / 验证平台** 与小型可运行原型，**不是**已规模化运营的生产级 SaaS。

源码公开便于技术审阅与本地复现；**未授权不得商用**，见 [LICENSE](./LICENSE)。

---

## 它解决什么

常见 Agent Demo 停在「能聊」。AgentForge 关注完整闭环：

**需求 → 工程计划 → 验收契约（编码前冻结并独立审查）→ 代码生成 → 测试/有界修复 → 沙箱验收 → 交付**

- Fail-closed：客观断言、Docker 隔离、ModelGateway 确定性 Mock、检查点恢复  
- 工程兜底：对已知平台假阳性做确定性 heal / reconcile，而不是靠「再让模型猜一轮」硬过  

---

## 构建流水线（V2）

`preflight → design → project_planning → acceptance_planning → acceptance_review → codegen → testing_and_repair → acceptance → export`

| 阶段 | 作用 |
|------|------|
| ProjectPlan | 动态规划独立 Python 工程（非固定模板点选） |
| 语义评审 | 对照需求审查计划（blocking / warning） |
| AcceptancePlan | 实现前冻结黑盒验收（fixtures + 客观断言） |
| 独立验收审查 | 另一角色审卷；仅翻转已知平台假阳性 |
| Codegen / Repair | 按文件生成；失败后有界修复（不削弱测试混过关） |
| 沙箱验收 | Docker 执行；需模型的用例走本地 Mock 网关 |
| 交付 | 检查点 + ZIP；目标工程可脱离平台运行 |

平台回归测试在 `backend/tests`（说明见 [docs/TEST_REPORT.md](docs/TEST_REPORT.md)），验证的是**平台契约**，不是「已交付 N 个生产 Agent」。

---

## 已跑通样例（小型原型）

| 方向 | 说明 |
|------|------|
| 电商客服工单分流 | 规则分类 / 优先级 + 可 Mock 草稿 + 批量汇总 |
| 本地知识库 RAG | 本地检索 + 引用作答 / 明确拒答 |
| 企业运维诊断 | 只读工具注册与多轮调用（主机 / 日志 / 指标桩） |

均为实验室 / 试点规模（本地数据、可 Mock 模型、CLI）。

---

## 演示

约 2 分钟录屏（工作台完整闭环）：  
https://github.com/zwx8/AgentForge/releases/tag/v0.4.0-showcase  
（资源文件：`AgentForge_demo_2min.mp4`）

主案例为本地知识库问答：编码前冻结验收计划 → 独立审查 → 生成 → 沙箱机判引用/拒答 → 下载工程 ZIP。

---

## 技术栈

Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 · PostgreSQL · LangGraph 风格多阶段流水线 · Docker 沙箱 · Next.js 工作台（可选）· uv / pytest / Ruff

---

## 仓库结构

```text
backend/app/   agents · api · sandbox · schemas · services …
frontend/src/  工作台与 API 代理
migrations/    Alembic
docs/          架构 · 操作 · 测试与发行说明
examples/      示例规格
scripts/       本地校验
```

- 架构：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)  
- 模块：[docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)  
- 文档索引：[docs/README.md](docs/README.md)  

---

## 快速开始（Windows）

完整说明见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

```powershell
uv sync
Copy-Item .env.example .env
# 编辑 .env：AGENTFORGE_API_KEY、平台 LLM、TARGET 模型等（勿提交真实密钥）

docker compose up -d postgres
uv run alembic upgrade head
uv run uvicorn backend.app.main:app --reload
```

- Health: http://127.0.0.1:8000/health  
- API 文档: http://127.0.0.1:8000/docs  
- 主路径：`POST /api/v1/agent-builds/v2`，或启动 `frontend` 工作台提交需求  

```powershell
uv run pytest -q
```

---

## 边界（便于技术评估）

| 本仓库能证明 | 本仓库不声称 |
|--------------|--------------|
| 多阶段自主研发闭环与门禁 | 企业生产平台一键交付 |
| 客观验收契约 + 沙箱机判 | 任意需求一次成功 |
| 大规模平台自动化回归 | 生成物已在客户生产服役 |
| 若干垂直小型原型端到端跑通 | 多租户 SaaS / SLA 运维 |

---

## License

[LICENSE](./LICENSE) — 允许浏览、克隆与本地运行；**商业使用需书面许可**。  
合作或授权可通过本仓库 Issues 联系。
