# AgentForge 系统架构

本文描述**当前主路径 V2 Agent Build** 的系统边界、LangGraph 设计子图、阶段数据流与模块调用关系。可按「三层」阅读：入口层 → 编排层 → 执行/门禁层。

---

## 1. 系统上下文

```mermaid
flowchart LR
  subgraph Client
    UI[Next.js 工作台]
    APIClient[curl / OpenAPI]
  end

  subgraph Platform["AgentForge 平台"]
    GW[FastAPI<br/>API Key 门禁]
    V2[AgentBuildV2Service]
    LG[LangGraph Design<br/>planner→architect→reviewer]
    Gen[Project / Acceptance / Codegen]
    SBX[Docker Sandbox<br/>Test + Acceptance]
    CP[(Checkpoint<br/>build_outputs)]
    DB[(PostgreSQL)]
  end

  subgraph External
    LLM[平台 LLM<br/>Ollama / DashScope]
    MGW[ModelGateway Mock<br/>沙箱内目标模型]
  end

  UI -->|同源 Route Handler<br/>服务端持 Key| GW
  APIClient -->|X-AgentForge-API-Key| GW
  GW --> V2
  V2 --> LG
  V2 --> Gen
  V2 --> SBX
  V2 --> CP
  V2 -.-> DB
  LG --> LLM
  Gen --> LLM
  SBX --> MGW
```

要点：

- 浏览器**不持有**云厂商 Key；前端只转发平台 `AGENTFORGE_BACKEND_API_KEY`。
- 平台规划/codegen 可走云端 Qwen；沙箱验收默认走 **ModelGateway 确定性 Mock**，不把 DashScope 凭证注入生成工程。
- 检查点支持中断恢复（`POST .../resume`）。

---

## 2. V2 构建流水线（主路径）

状态字段：`stage`（见 `agent_build_v2_service._run`）。

```mermaid
flowchart TD
  Q[queued] --> PF[preflight]
  PF --> DES[design]
  DES --> PP[project_planning]
  PP --> AP[acceptance_planning]
  AP --> AR[acceptance_review]
  AR -->|门禁通过| CG[code_generation]
  AR -->|拒绝 / 不可行| FAIL1[fail-closed]
  CG --> TR[testing_and_repair]
  TR -->|单测通过| ACC[acceptance]
  TR -->|失败耗尽| FAIL2[fail-closed]
  ACC -->|acceptance_gate.passed| EXP[export]
  ACC -->|证据不全 / 未通过| FAIL3[fail-closed]
  EXP --> DONE[completed + ZIP]

  PF -.->|Docker 不可用| FAIL0[fail-closed]
```

| Stage | 做什么 | 关键产出 |
|-------|--------|----------|
| `preflight` | Docker / 沙箱就绪检查 | `preflight` |
| `design` | LangGraph：计划 → 规格 → 评审（通过即停，不跑遗留 generator） | `development_plan`, `agent_spec` |
| `project_planning` | 动态规划独立 Python 工程结构 | `ProjectPlan` |
| `acceptance_planning` | **实现前**冻结黑盒验收草案 | `AcceptancePlan` |
| `acceptance_review` | 独立审卷 + heal / 有界 repair；不通过则不准 codegen | `acceptance_plan_review` |
| `code_generation` | 按文件生成 + 自适应修复 | `files` |
| `testing_and_repair` | 沙箱跑项目测试 + RuntimeRepair | `test_report` |
| `acceptance` | 独立验收执行 + AcceptanceRepair；校验绑定与证据 | `acceptance_report`, `acceptance_gate` |
| `export` | 打包 ZIP | `archive` |

设计原则：**验收契约冻结在编码之前**；编码后不得为了「让现有代码通过」去改写已评审的 oracle。

---

## 3. LangGraph 节点（design 子图）

`design` 阶段调用 `build_agent_graph()`（`backend/app/agents/graph.py`）。  
共享状态：`AgentBuildState`（`request` → `plan` → `agent_spec` → `review_*`）。

```mermaid
flowchart TD
  START([START]) --> planner
  planner --> architect
  architect --> reviewer
  reviewer -->|generate| generator
  reviewer -->|revise| revision
  reviewer -->|evaluate| evaluator
  revision --> architect
  generator --> evaluator
  evaluator --> ENDN([END])

  classDef v2 fill:#e8f5e9,stroke:#2e7d32
  class planner,architect,reviewer v2
```

V2 实际用法（代码注释与实现一致）：

- 注入 LLM `PlannerService` + `ArchitectService`。
- `graph.stream(...)` 在 **`review_passed is True` 时提前结束**。
- **不进入**遗留 `generator` / `evaluator` 节点；工程生成改由后续 `AutonomousProjectGenerator` 等独立服务完成。

节点职责：

| 节点 | 模块 | 职责 |
|------|------|------|
| `planner` | `agents/planner/` | 需求 → 结构化 plan；可含语义评审 |
| `architect` | `agents/architect/` | plan → 校验后的 `AgentSpec` |
| `reviewer` | `agents/nodes.py` | 规格门禁；决定 generate / revise / evaluate |
| `revision` | `agents/nodes.py` | 带反馈回到 architect |
| `generator` / `evaluator` | 遗留路径 | V1/图完整编译路径保留；**V2 主路径不用** |

---

## 4. 数据流（制品如何传递）

```mermaid
flowchart LR
  R[User Request] --> Plan[development_plan]
  Plan --> Spec[agent_spec]
  Plan --> PPlan[ProjectPlan]
  Spec --> PPlan
  PPlan --> APlan[AcceptancePlan<br/>fixtures + cases + oracles]
  APlan --> Review[acceptance_plan_review]
  Review -->|passed| Files[generated files]
  PPlan --> Files
  Files --> Unit[runtime test_report]
  Files --> AccRun[acceptance_report]
  APlan --> AccRun
  AccRun --> Gate[acceptance_gate]
  Unit --> Gate
  Review --> Gate
  Gate -->|passed| Zip[agent-project.zip]
```

检查点（`BuildCheckpoint`）按阶段原子写入：`request`、计划、验收草案、评审、源码、测试/验收报告。恢复时禁止「有代码却无有效冻结验收」等不一致状态。

---

## 5. 模块调用关系（V2 核心）

```mermaid
flowchart TB
  API["api/routes/agent_builds_v2.py"]
  SVC["services/agent_build_v2_service.py"]

  API --> SVC

  SVC --> PF["sandbox/preflight"]
  SVC --> Graph["agents/graph.build_agent_graph"]
  SVC --> PPS["generator/project_planning_service"]
  SVC --> APS["generator/acceptance_planning_service"]
  SVC --> APR["generator/acceptance_plan_reviewer"]
  SVC --> APG["generator/autonomous_project_generator"]
  SVC --> RRC["generator/runtime_repair_service"]
  SVC --> ARC["generator/acceptance_repair_controller"]
  SVC --> ARun["sandbox/acceptance_runner"]
  SVC --> Zip["create_project_zip"]

  Graph --> Pl["planner/service"]
  Graph --> Ar["architect/service"]
  APS --> Heal["heal_acceptance_plan"]
  ARun --> MG["sandbox/model_gateway"]
  ARun --> AE["sandbox/assertion_evaluator"]
  APG --> LLM["llm/*"]
  Pl --> LLM
  Ar --> LLM
  PPS --> LLM
  APS --> LLM
  APR --> LLM
  RRC --> LLM
```

分层读法：

1. **入口**：`agent_builds_v2` + `require_api_key`
2. **编排**：`AgentBuildV2Service._run` 推进 stage / checkpoint
3. **设计子图**：LangGraph（planner / architect / reviewer）
4. **工程化服务**：ProjectPlan → AcceptancePlan → Codegen → Repair
5. **门禁执行**：Docker 沙箱、客观断言、ModelGateway、acceptance_gate

---

## 6. 与前端的对应关系

| 前端 | 后端 |
|------|------|
| `POST /api/builds` | `POST /api/v1/agent-builds/v2` |
| `GET /api/builds/{id}` | 状态 + `stage` |
| `GET .../report` | 阶段报告 JSON |
| `GET .../download` | 仅验收通过后的 ZIP |
| `POST .../resume` | 从检查点恢复 |

前端只展示 `status` / `stage`；不执行沙箱，不接触云厂商 LLM Key。
