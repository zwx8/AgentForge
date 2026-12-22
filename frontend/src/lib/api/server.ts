import { NextResponse } from "next/server";

export async function proxy(path: string, method = "GET", body?: string) {
  const key = process.env.AGENTFORGE_BACKEND_API_KEY;

  if (!key) {
    return NextResponse.json(
      { detail: "尚未配置服务端 API Key" },
      { status: 503 },
    );
  }

  // ZIP responses can be much larger than status/report JSON. Give the
  // streamed download more time so the proxy does not cut it off at 15s.
  const timeoutMs = path.endsWith("/download") ? 120_000 : 15_000;

  try {
    const backendUrl = (
      process.env.AGENTFORGE_BACKEND_URL || "http://127.0.0.1:8000"
    ).replace(/\/$/, "");

    const response = await fetch(
      `${backendUrl}/api/v1/agent-builds/v2${path}`,
      {
        method,
        body,
        headers: {
          "X-AgentForge-API-Key": key,
          "Content-Type": "application/json",
        },
        cache: "no-store",
        signal: AbortSignal.timeout(timeoutMs),
      },
    );

    if (!response.ok) {
      const messages: Record<number, string> = {
        401: "后端认证失败",
        404: "任务或检查点不存在",
        409: "当前任务状态不允许此操作",
        429: "研发队列已满",
        422: "需求格式无效",
        503: "研发服务不可用",
      };

      return NextResponse.json(
        { detail: messages[response.status] || "后端请求失败" },
        { status: response.status },
      );
    }

    return new Response(response.body, {
      status: response.status,
      headers: {
        "Content-Type":
          response.headers.get("content-type") || "application/json",
        "Cache-Control": "no-store",
        ...(path.endsWith("/download")
          ? { "Content-Disposition": "attachment; filename=agent-project.zip" }
          : {}),
      },
    });
  } catch {
    return NextResponse.json(
      {
        detail:
          "无法连接后端或请求超时；提交结果可能未知，请勿立即重复提交。",
      },
      { status: 502 },
    );
  }
}

export function validId(id: string) {
  return /^[a-f0-9]{32}$/.test(id);
}

export function sameOrigin(request: Request) {
  const origin = request.headers.get("origin");
  return origin === new URL(request.url).origin;
}
