# AgentForge 平台回归测试报告

- **报告日期：** 2026-12-17  
- **代码分支：** `main`  
- **历史里程碑口径：** [releases/v0.3.8.md](./releases/v0.3.8.md) 记载「1868 项通过」（当时快照）

---

## 1. 一句话结论

在默认本地配置下，平台 `backend/tests` 全量收集 **2280** 条；同日稳定复跑结果为 **2261 passed / 19 skipped / 0 failed**（约 37s）。  
测的是 **AgentForge 平台模块契约与门禁行为**，不是「已向客户交付 N 个生产 Agent」。

---

## 2. 统计口径

| 口径项 | 定义 |
|--------|------|
| **统计对象** | `backend/tests` 下由 pytest 收集的 nodeid（含 parametrize 展开） |
| **命令** | `uv run pytest`（`pyproject.toml`：`testpaths = ["backend/tests"]`） |
| **通过** | 断言成功结束 |
| **跳过** | 条件未满足（见 §5），**不计入失败** |
| **失败** | 断言/异常导致失败 |
| **不包含** | 前端 E2E、真实 DashScope 计费跑批、手工演示脚本、生成物在客户环境的 SLA |

### 数字为什么会变？

| 数字 | 来源 | 含义 |
|------|------|------|
| **1868** | v0.3.8 发布记录 | 该里程碑时点的「通过」快照 |
| **2280** | 本报告 `pytest --collect-only` | **当前树**可收集总数 |
| **2261 / 19 / 0** | 本报告执行日复跑 | 默认环境下的通过 / 跳过 / 失败 |

用例会随功能增加而增长；对外陈述应带上**日期与命令**，避免把历史「1868」说成「永远固定」。

### 诚实边界

- ✅ 证明：规划、验收契约、codegen/repair、沙箱断言、检查点等**平台逻辑**有自动化回归。  
- ❌ 不证明：任意自然语言需求一次生成成功；生成工程已在生产服役；云端模型质量由本套单测担保。

---

## 3. 用例分类（按文件名域归并）

对当前收集的 **2280** 条按测试文件主题归类（同一文件可含单元 + 轻量集成；parametrize 已展开）：

| 分类 | 约条数 | 主要覆盖 |
|------|--------|----------|
| **Codegen / 修复** | 786 | 按文件生成、自适应修复、任务拆解、并行生成、静态分析、历史回放 |
| **工程规划 ProjectPlan** | 505 | 计划生成/归一化/一致性/质量/语义评审/修复协议 |
| **工具与解析器** | 260 | 工具编目、PDF/Word、配置校验、样例查询工具 |
| **独立验收 Acceptance** | 242 | 验收规划、审卷、heal、断言、行为/语义评估、ModelGateway |
| **审计 / 审批 / Postgres** | 162 | 审批审计链、告警、Postgres 标记集成（多数默认 skip） |
| **沙箱 / 运行时修复 / 检查点** | 100 | preflight、executor、workspace、runtime repair、checkpoint |
| **API / Build 服务** | 86 | V1/V2 build API、执行服务、交付契约 |
| **设计子图（Planner/Architect）** | 76 | LangGraph 设计路径、规格与工具需求 |
| **LLM 适配与路由** | 39 | OpenAI-compatible 适配、路由、诊断 |
| **遥测及其他** | 24 | build metrics 等 |
| **合计** | **2280** | |

> 归类为粗粒度映射；精确归属以文件名为准，见仓库 `backend/tests/test_*.py`。

### 与 V2 流水线的对应关系

```text
preflight/sandbox     → 沙箱 / preflight 类
design (LangGraph)    → Planner / Architect 类
project_planning      → ProjectPlan 类
acceptance_*          → Acceptance 类
code_generation       → Codegen 类
testing_and_repair    → Runtime repair / sandbox runner 类
acceptance gate       → Assertion / ModelGateway / V2 acceptance 类
export / API          → API / delivery 类
```

---

## 4. 执行结果

### 4.1 稳定复跑结果

| 指标 | 数值 |
|------|------|
| 收集总数 | 2280 |
| **Passed** | **2261** |
| **Skipped** | **19** |
| **Failed** | **0** |
| 耗时 | ~37s |
| 环境 | Windows；Python 3.12.16（uv）；未设 Docker/PG 集成开关 |

### 4.2 同日首次全量（过程记录）

| 指标 | 数值 |
|------|------|
| Passed / Failed / Skipped | 2223 / **38** / 19 |
| 说明 | 原失败 nodeid **单独重跑全部通过**；全量复跑归零失败 → 按**偶发干扰**记录，不作为稳定缺陷清单 |

### 4.3 前端与静态检查（同属「可运行」证据，不计入 2280）

| 检查 | 结果 |
|------|------|
| `pnpm typecheck` | 通过 |
| `ruff check .` | 未清零（风格债，不阻断 API 启动） |

---

## 5. 跳过项说明（19）

默认跳过 **不是失败**，需显式打开：

| 条件 | 作用 |
|------|------|
| `AGENTFORGE_RUN_DOCKER_TESTS=1` | 真实 Docker 验收启动契约（约 2 条） |
| `AGENTFORGE_TEST_DATABASE_URL=...` | 隔离 Postgres 集成 / 审计并发等（约 17 条，`pytest.mark.postgres`） |

打开后应单独报告结果，避免与「默认本地回归」口径混谈。

---

## 6. 如何复现本报告数字

```powershell
# 收集
uv run pytest --collect-only -q

# 默认全量
uv run pytest -q

# 可选：真实 Docker 子集
$env:AGENTFORGE_RUN_DOCKER_TESTS = "1"
uv run pytest backend/tests/test_acceptance_launch_contract.py -q
```

---

## 7. 修订记录

| 日期 | 变更 |
|------|------|
| 2026-12-17 | 初版：分类、口径与执行结果 |
