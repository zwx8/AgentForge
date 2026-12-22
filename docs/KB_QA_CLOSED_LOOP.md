# KB-QA 闭环收口清单

针对反复跑的 **local knowledge-base Q&A** showcase brief：把多段流水线契约钉死，而不是等下一次 build 再打地鼠。

> 可以一次性把「当前这条 local KB-QA 闭环」工程化修完、锁住。  
> 不能保证「任意生成结果永远不再失败」——那是生成不确定性，靠契约收窄 + heal + 回归持续收敛。

机器可读清单见：`backend/app/schemas/kb_qa_closed_loop.py`（`KB_QA_CLOSED_LOOP_CHECKLIST`）。

**单一契约内核**：`backend/app/schemas/kb_qa_canonical_contract.py`  
签名 / 检索键 / CLI / 扁平布局 / 引用·拒答 / 验收模板 / Spec 对齐入口均只在此定义；`project_design_contract` / `acceptance_design_contract` / `kb_qa_closed_loop` 只再导出。规划路径在每次 LLM emit 后调用 `apply_kb_qa_canonical_alignment`，语义评审只看到已覆盖写的 Spec+Plan。

## 1. 契约清单（允许面）

| 面 | 规范 |
|----|------|
| CLI | 仅 `load` / `ask` / `interactive` |
| `chunk_text` | `chunk_text(text, source="", chunk_size=..., overlap=...)`（`source` 必须可省略） |
| VectorStore | `add(self, chunks, embeddings)` |
| 检索 | `search_knowledge_base(query, top_k=3) -> dict` |
| 引用 / 拒答 | 命中：`[Source:]` / `[来源:]`；空检索：`无法回答` / `cannot answer` |
| 向量库路径 | 默认 `/tmp/agentforge_vector_store.json`；尊重 `VECTOR_STORE_PATH` 等 env |
| `requires_model` | ask / interactive 走 ModelGateway mock，与 citation/拒答 oracle 对齐 |

## 2. 单点真相：canonical → normalize → heal

- **契约内核**：`kb_qa_canonical_contract`（常量 + `apply_kb_qa_canonical_alignment` + prompt 冻结块）
- **规划钉死**：`ProjectPlanNormalizer` → `apply_kb_qa_project_design_contracts`；规划服务在 validate 前再跑一次 canonical alignment（Spec 检索键与 Plan 同写）
- **验收模板**：`ACCEPTANCE_CRITERIA`（经 `LOCAL_KB_QA_ACCEPTANCE_TEMPLATES` 再导出）
- **测试模板**：`kb_qa_test_templates.py`（codegen 可跳过 LLM）
- **生成后 heal**：`heal_kb_qa_generated_content` / `apply_kb_qa_heals_to_project_files`
- **发明 API 硬闸**：`validate_kb_qa_codegen_contract`

别名表：`RETRIEVAL_ALIASES` / `CHUNK_ALIASES`（`kb_qa_canonical_contract.py`）。

已知回归标签：`cb3faf9a`（chunk_text source）、`c8d1`（mock citation）、`ccb0eee`（弱 fixture oracle）、`04068f18`（load 步 fixture 词如 simplicity）、`c9aa4335`（扁平 `tools.py` 非 `src/<pkg>/`）、`c5538f44`（search 返回键 / chunk_text list[dict] 单一规范）、`174ab7`（/tmp 路径）、`b486e_cjk_embed`（mock embed 中英混排：拉丁整词 + 汉字 bigram + 中英停用词，避免粘连整词正交）、`invented_api_gate` 等。

## 3. 离线 E2E（不跑完整线上 build）

```bash
uv run pytest backend/tests/test_kb_qa_canonical_alignment.py \
  backend/tests/test_kb_qa_closed_loop_checklist.py \
  backend/tests/test_kb_qa_acceptance_closed_loop.py -q
```

断言：

- 清单 heal 符号可解析、模板路径可解析
- mismatched `chunk_text(source)` → heal → 本地 pytest 过关
- 验收 mock ↔ 冻结 oracle（citation / 拒答 / interactive）

## 4. 失败分类

| 类别 | 含义 | 动作 |
|------|------|------|
| `contract_mismatch` | 平台契约错配（签名、路径、oracle） | 改 heal/模板，不烧 LLM 轮次 |
| `business_logic` | 纯业务断言/行为 | 才算模型/生成问题 |
| `infrastructure` | Docker / pip / 网络 | 运维/沙箱 |

入口：`classify_engineering_failure`；repair 上下文会写入 `failure_focus.failure_classification`。

## 工程层结构性漏洞（为何总像「又出新问题」）

根因不是单点 bug 修不完，而是 **多真相源未合并成一门禁**：

| 漏洞 | 表现 | 收口手段 |
|------|------|----------|
| AgentSpec ↔ ProjectPlan 双轨 | Spec 写 `matched_chunks`，Plan 写 `retrieved_chunks`，语义评审卡死 | `apply_kb_qa_canonical_alignment` 同源覆盖写 `SEARCH_RESULT_KEYS` |
| 规划 LLM 自由发挥 | 同文件里「list[str]」与 `-> list[dict]` 并存 | normalize + canonical 入口 **strip + 钉死**，不靠 LLM 自修 |
| 模板/布局假设不一致 | 扁平 `import tools` vs `src/<pkg>/` | 强制扁平 + importlib |
| 验收 oracle 与实现证明错位 | fixture 词当 load 成功证明 | load/ask 角色 heal |
| 语义评审在契约钉死之前/之后仍读到脏文案 | 5 轮 repair 仍同一 interface_contract | **先确定性 normalize，再语义评审**；脏键/脏返回类型不得进入评审 |
| 清单未覆盖的旁支面 | 第一次执行到才爆 | 每个线上洞 → checklist 一行 + 离线回归 |

操作纪律：线上洞只允许 **扩清单**，不允许「再让模型猜一轮」当主修法。

## 不做承诺

换需求形态、新 agent 类型上的全新缺口，以及 LLM 每次发明的新 API —— 只能靠本清单持续扩面，而不是「一次修完宇宙」。
