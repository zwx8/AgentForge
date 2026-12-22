"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useEffect, useMemo, useSyncExternalStore } from "react";
import { api } from "@/lib/api/client";
import {
  historyItems,
  remember,
  subscribeHistory,
  type HistoryItem,
} from "@/lib/build-history";
import {
  buildTitle,
  stages,
  statusLabels,
  type Build,
  type BuildList,
  type BuildStatus,
} from "@/types/build";

function snapshot() {
  return JSON.stringify(historyItems());
}

function mergeHistory(local: HistoryItem[], remote: Build[]): HistoryItem[] {
  const byId = new Map<string, HistoryItem>();
  for (const item of local) {
    byId.set(item.build_id, item);
  }
  for (const build of remote) {
    const previous = byId.get(build.build_id);
    byId.set(build.build_id, {
      build_id: build.build_id,
      title: buildTitle(build),
      project_name: build.project_name ?? previous?.project_name ?? null,
      agent_name: build.agent_name ?? previous?.agent_name ?? null,
      request_preview: build.request_preview ?? previous?.request_preview ?? null,
      status: build.status ?? previous?.status ?? null,
      stage: build.stage ?? previous?.stage ?? null,
      updated_at: build.updated_at ?? previous?.updated_at ?? null,
    });
  }
  return [...byId.values()].sort((a, b) =>
    String(b.updated_at || "").localeCompare(String(a.updated_at || "")),
  );
}

export default function Page() {
  const local = JSON.parse(
    useSyncExternalStore(subscribeHistory, snapshot, () => "[]"),
  ) as HistoryItem[];

  const q = useQuery({
    queryKey: ["builds"],
    queryFn: () => api<BuildList>(""),
    retry: false,
    refetchOnWindowFocus: true,
  });

  useEffect(() => {
    if (!q.data?.builds?.length) {
      return;
    }
    for (const build of q.data.builds) {
      remember(build);
    }
  }, [q.data]);

  const items = useMemo(
    () => mergeHistory(local, q.data?.builds || []),
    [local, q.data],
  );

  return (
    <main className="af-content">
      <h1>本机任务历史</h1>
      <p className="af-note">
        优先展示后端持久化任务；本机也会缓存标题，重启平台后仍可从检查点恢复查看。
      </p>
      {q.isPending && items.length === 0 && <p>正在同步历史任务…</p>}
      {q.error && (
        <p className="af-error" role="alert">
          后端历史同步失败：{q.error.message}。仍显示本机缓存。
        </p>
      )}
      {items.length === 0 ? (
        <p>暂无任务</p>
      ) : (
        items.map((item) => {
          const status = item.status as BuildStatus | null;
          return (
            <article className="af-panel" key={item.build_id}>
              <h2>
                <Link href={`/workspace/builds/${item.build_id}`}>
                  {item.title}
                </Link>
              </h2>
              <p>
                {status ? statusLabels[status] || status : "状态未知"}
                {item.stage ? ` · ${stages[item.stage] || item.stage}` : ""}
              </p>
              {item.project_name && <p>项目：{item.project_name}</p>}
              <p className="af-note">编号：{item.build_id}</p>
              <p>
                <Link href={`/workspace/builds/${item.build_id}`}>查看详情 →</Link>
              </p>
            </article>
          );
        })
      )}
    </main>
  );
}
