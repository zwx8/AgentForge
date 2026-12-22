export type BuildStatus = "queued" | "running" | "completed" | "failed";

export type Build = {
  build_id: string;
  status: BuildStatus;
  stage: string;
  created_at: string | null;
  updated_at: string | null;
  error: string | null;
  title?: string | null;
  project_name?: string | null;
  agent_name?: string | null;
  request_preview?: string | null;
  progress?: {
    elapsed_seconds?: number;
    stage_seconds?: Record<string, number>;
    total_files?: number;
    completed_files?: number;
    model?: {
      calls?: number;
      total_tokens?: number;
      prompt_tokens?: number;
      completion_tokens?: number;
      failures?: number;
      retries?: number;
    };
  };
};

export type BuildList = {
  builds: Build[];
};

/**
 * Stage names emitted by AgentBuildV2Service.
 * Keep the fallback in the UI for forward-compatible backend stages.
 */
export const stages: Record<string, string> = {
  queued: "等待研发",
  preflight: "环境前置检查",
  design: "需求分析与架构设计",
  project_planning: "工程规划与一致性审查",
  acceptance_planning: "独立验收规划",
  acceptance_review: "验收计划独立审查",
  code_generation: "自主源码生成",
  testing_and_repair: "工程测试与自主修复",
  acceptance: "独立业务验收与修复",
  export: "工程打包与交付校验",
  completed: "研发完成",
  interrupted: "服务中断（可恢复）",
};

export const statusLabels: Record<BuildStatus, string> = {
  queued: "等待研发",
  running: "正在研发",
  completed: "研发完成",
  failed: "研发失败",
};

function shortenTitle(value: string, max = 28) {
  const text = value.replace(/\s+/g, " ").trim();
  if (text.length <= max) {
    return text;
  }
  return `${text.slice(0, max).trim()}…`;
}

export function buildTitle(build: Pick<Build, "build_id" | "title" | "project_name" | "agent_name" | "request_preview">) {
  const preferred =
    build.project_name?.trim() ||
    build.agent_name?.trim() ||
    build.title?.trim() ||
    build.request_preview?.trim() ||
    `任务 ${build.build_id.slice(0, 8)}`;
  return shortenTitle(preferred);
}
