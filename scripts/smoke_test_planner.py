import json
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from backend.app.agents.graph import build_agent_graph
from backend.app.llm import create_llm_client
from backend.app.schemas.agent_spec import ModelConfig

USER_REQUEST = """
创建一个企业知识库智能助手。

要求：
1. 支持 PDF、Word 企业文档检索。
2. 使用 RAG 提高回答准确率。
3. 支持 Rerank 重排序。
4. 支持跨会话长期记忆。
5. 可以查询企业内部订单 API。
6. 所有涉及外部操作的行为必须经过人工审批。
7. 生成完整的 Agent 实现规划。
"""


def main():
    print("=" * 60)
    print("AgentForge Real Planner Test")
    print("=" * 60)

    print("\nUser requirement:")
    print(USER_REQUEST)

    with create_llm_client() as llm:
        print("\nInitializing LangGraph...")

        graph = build_agent_graph(
            checkpointer=InMemorySaver(),
            # Builder LLM: generates AgentPlan.
            llm_client=llm,
            # Architect LLM: generates architecture decisions.
            architect_llm_client=llm,
            # Target Agent model: independently configurable.
            target_model=ModelConfig(
                provider="ollama",
                model="qwen3:4b-instruct",
                base_url="http://localhost:11434/v1",
                temperature=0.2,
                max_output_tokens=2048,
            ),
        )

        config = {
            "configurable": {
                "thread_id": str(uuid4()),
            }
        }

        print("\nCalling Qwen3 Planner...")

        result = graph.invoke(
            {
                "request": USER_REQUEST,
                "max_revisions": 2,
            },
            config=config,
        )

        print("\n" + "=" * 60)
        print("PLANNER RESULT")
        print("=" * 60)

        print(
            json.dumps(
                result["plan"],
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\n" + "=" * 60)
        print("PLANNER EVALUATION")
        print("=" * 60)

        print(
            json.dumps(
                result["planner_evaluation"],
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\n" + "=" * 60)
        print("FINAL AGENT SPEC")
        print("=" * 60)

        print(
            json.dumps(
                result["agent_spec"],
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\nWorkflow status:", result["status"])

        print(
            "Generated files:",
            list(result["generated_files"].keys()),
        )

        assert result["status"] == "completed"

        assert result["planner_evaluation"]["passed"] is True

        assert result["agent_spec"]["runtime"]["require_approval_for_side_effects"] is True

        assert "agent_spec.json" in result["generated_files"]

        print("\nSUCCESS: Real LLM Planner completed!")


if __name__ == "__main__":
    main()
