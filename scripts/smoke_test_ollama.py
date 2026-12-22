from pathlib import Path

from backend.app.llm import create_llm_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    question = "请用中文解释什么是 Multi-Agent，并举一个企业知识库应用的例子。"

    print("========== PROJECT CHECK ==========")
    print("Project root:", PROJECT_ROOT)
    print("Question:", question)

    print("\n========== MODEL CHECK ==========")

    with create_llm_client() as llm:
        models = llm.list_models()
        print("Available models:", models)

        result = llm.chat(
            [
                {
                    "role": "system",
                    "content": ("你是 AgentForge 的中文 AI 助手。请始终使用简体中文回答。"),
                },
                {
                    "role": "user",
                    "content": question,
                },
            ]
        )

        print("\n========== LLM RESULT ==========")
        print("Model:", result.model)
        print("Answer:", result.content)
        print("Prompt tokens:", result.prompt_tokens)
        print("Completion tokens:", result.completion_tokens)
        print("Total tokens:", result.total_tokens)
        print("Latency:", result.latency_ms, "ms")


if __name__ == "__main__":
    main()
