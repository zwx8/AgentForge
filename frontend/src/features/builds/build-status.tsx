"use client";

import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { api } from "@/lib/api/client";
import { remember } from "@/lib/build-history";
import { buildTitle, stages, statusLabels, type Build } from "@/types/build";

export function BuildStatus({ id }: { id: string }) {
  const router = useRouter();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const lock = useRef(false);

  const q = useQuery({
    queryKey: ["build", id],
    queryFn: () => api<Build>(`/${id}`),
    retry: false,
    // Keep polling after transient network errors. Stop only after the backend
    // reports a terminal task state.
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "completed" || status === "failed" ? false : 3000;
    },
  });

  const build = q.data;

  useEffect(() => {
    if (!build) {
      return;
    }
    remember(build);
  }, [build]);

  async function resume() {
    if (
      lock.current ||
      !window.confirm("恢复任务可能继续产生模型费用，确认恢复？")
    ) {
      return;
    }

    lock.current = true;
    setBusy(true);
    setError("");

    try {
      const next = await api<Build>(`/${id}/resume`, {});
      remember(next);
      router.push(`/workspace/builds/${next.build_id}`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "恢复失败");
    } finally {
      lock.current = false;
      setBusy(false);
    }
  }

  const title = build ? buildTitle(build) : `任务 ${id.slice(0, 8)}`;

  return (
    <main className="af-content">
      <h1 className="af-task-title">{title}</h1>
      <p className="af-task-subtitle">
        {build?.project_name
          ? `Agent 项目：${build.project_name}`
          : build?.agent_name
            ? `Agent：${build.agent_name}`
            : "项目名称将在架构设计完成后自动更新"}
      </p>
      <p className="af-note af-id">任务编号：{id}</p>

      {q.isPending && <p>正在读取真实研发状态…</p>}

      {q.error && (
        <p role="alert" className="af-error">
          {q.error.message}{" "}
          <button onClick={() => void q.refetch()}>重新查询</button>
        </p>
      )}

      {build && (
        <>
          <section className="af-panel" aria-live="polite">
            <h2>{statusLabels[build.status]}</h2>
            <p>当前阶段：{stages[build.stage] || build.stage}</p>
            <p>
              已生成文件：{build.progress?.completed_files ?? "—"} /{" "}
              {build.progress?.total_files ?? "—"}
            </p>
            <p>
              模型调用：{build.progress?.model?.calls ?? "—"} · Token：
              {build.progress?.model?.total_tokens ?? "—"}
            </p>
            <p>
              耗时：
              {build.progress?.elapsed_seconds === undefined
                ? "—"
                : `${Math.round(build.progress.elapsed_seconds)} 秒`}
            </p>
            {build.error && <p className="af-error">{build.error}</p>}
          </section>

          <div className="af-actions">
            <button
              className="action secondary"
              onClick={() => void q.refetch()}
            >
              刷新状态
            </button>
            <a
              className="action secondary"
              href={`/api/builds/${id}/report`}
              target="_blank"
              rel="noreferrer"
            >
              查看原始报告
            </a>
            {build.status === "completed" && (
              <a className="action primary" href={`/api/builds/${id}/download`}>
                下载工程 ZIP
              </a>
            )}
          </div>
        </>
      )}

      {/* A query/network error does not prove the backend task failed. */}
      {build?.status === "failed" && (
        <button
          className="action secondary"
          disabled={busy}
          onClick={() => void resume()}
        >
          {busy ? "恢复中…" : "尝试从检查点恢复"}
        </button>
      )}

      {error && <p role="alert" className="af-error">{error}</p>}
    </main>
  );
}
