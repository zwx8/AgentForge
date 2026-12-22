export type HistoryItem = {
  build_id: string;
  title: string;
  project_name?: string | null;
  agent_name?: string | null;
  request_preview?: string | null;
  status?: string | null;
  stage?: string | null;
  updated_at?: string | null;
};

const key = "af-build-history-v2";
const legacyKey = "af-build-ids";

function isId(value: unknown): value is string {
  return typeof value === "string" && /^[a-f0-9]{32}$/.test(value);
}

function normalizeItem(value: unknown): HistoryItem | null {
  if (isId(value)) {
    return { build_id: value, title: `任务 ${value.slice(0, 8)}` };
  }
  if (!value || typeof value !== "object") {
    return null;
  }
  const record = value as Record<string, unknown>;
  if (!isId(record.build_id)) {
    return null;
  }
  const title =
    (typeof record.title === "string" && record.title.trim()) ||
    (typeof record.project_name === "string" && record.project_name.trim()) ||
    (typeof record.agent_name === "string" && record.agent_name.trim()) ||
    (typeof record.request_preview === "string" && record.request_preview.trim()) ||
    `任务 ${record.build_id.slice(0, 8)}`;
  return {
    build_id: record.build_id,
    title,
    project_name: typeof record.project_name === "string" ? record.project_name : null,
    agent_name: typeof record.agent_name === "string" ? record.agent_name : null,
    request_preview:
      typeof record.request_preview === "string" ? record.request_preview : null,
    status: typeof record.status === "string" ? record.status : null,
    stage: typeof record.stage === "string" ? record.stage : null,
    updated_at: typeof record.updated_at === "string" ? record.updated_at : null,
  };
}

function readRaw(): unknown {
  try {
    const current = localStorage.getItem(key);
    if (current) {
      return JSON.parse(current);
    }
    const legacy = localStorage.getItem(legacyKey);
    return legacy ? JSON.parse(legacy) : [];
  } catch {
    return [];
  }
}

export function historyItems(): HistoryItem[] {
  const data = readRaw();
  if (!Array.isArray(data)) {
    return [];
  }
  const items: HistoryItem[] = [];
  const seen = new Set<string>();
  for (const entry of data) {
    const item = normalizeItem(entry);
    if (!item || seen.has(item.build_id)) {
      continue;
    }
    seen.add(item.build_id);
    items.push(item);
  }
  return items.slice(0, 50);
}

export function historyIds(): string[] {
  return historyItems().map((item) => item.build_id);
}

export function remember(
  build: {
    build_id: string;
    title?: string | null;
    project_name?: string | null;
    agent_name?: string | null;
    request_preview?: string | null;
    status?: string | null;
    stage?: string | null;
    updated_at?: string | null;
  },
) {
  if (!isId(build.build_id)) {
    return;
  }
  const existing = historyItems();
  const previous = existing.find((item) => item.build_id === build.build_id);
  const next: HistoryItem = {
    build_id: build.build_id,
    title:
      (build.title && build.title.trim()) ||
      (build.project_name && build.project_name.trim()) ||
      (build.agent_name && build.agent_name.trim()) ||
      (build.request_preview && build.request_preview.trim()) ||
      previous?.title ||
      `任务 ${build.build_id.slice(0, 8)}`,
    project_name: build.project_name ?? previous?.project_name ?? null,
    agent_name: build.agent_name ?? previous?.agent_name ?? null,
    request_preview: build.request_preview ?? previous?.request_preview ?? null,
    status: build.status ?? previous?.status ?? null,
    stage: build.stage ?? previous?.stage ?? null,
    updated_at: build.updated_at ?? previous?.updated_at ?? null,
  };
  const merged = [next, ...existing.filter((item) => item.build_id !== build.build_id)].slice(
    0,
    50,
  );
  try {
    localStorage.setItem(key, JSON.stringify(merged));
    localStorage.setItem(legacyKey, JSON.stringify(merged.map((item) => item.build_id)));
    window.dispatchEvent(new Event("af-history"));
  } catch {
    // Ignore quota / private-mode failures; history is best-effort.
  }
}

export function subscribeHistory(onStoreChange: () => void) {
  const handler = () => onStoreChange();
  window.addEventListener("storage", handler);
  window.addEventListener("af-history", handler);
  return () => {
    window.removeEventListener("storage", handler);
    window.removeEventListener("af-history", handler);
  };
}
