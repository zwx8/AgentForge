import { proxy, sameOrigin } from "@/lib/api/server";

export async function GET() {
  return proxy("");
}

export async function POST(request: Request) {
  if (!sameOrigin(request)) {
    return Response.json({ detail: "禁止跨站提交" }, { status: 403 });
  }
  try {
    const raw = await request.text();
    if (raw.length > 120000) {
      return Response.json({ detail: "请求过长" }, { status: 413 });
    }
    const data = JSON.parse(raw);
    const value = typeof data?.request === "string" ? data.request.trim() : "";
    if (!value || Array.from(value).length > 8000) {
      return Response.json({ detail: "请输入1至8000字符的需求" }, { status: 422 });
    }
    return proxy("", "POST", JSON.stringify({ request: value }));
  } catch {
    return Response.json({ detail: "无效请求" }, { status: 400 });
  }
}

