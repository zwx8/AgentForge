# AgentForge 前端

AgentForge 前端基于 Next.js App Router，负责研发需求提交、V2 构建状态查询、研发报告入口和 ZIP 下载。浏览器不直接持有后端 API Key；请求由 Next.js Route Handlers 转发到 FastAPI。

## 环境要求

- Node.js 22 或兼容的较新 LTS 版本
- pnpm 12（项目 `package.json` 声明的包管理器版本）
- AgentForge FastAPI 后端已启动，并配置 `AGENTFORGE_API_KEY`

## 配置环境变量

复制 `.env.example` 为 `.env.local`，然后填写后端地址和密钥：

```dotenv
AGENTFORGE_BACKEND_URL=http://127.0.0.1:8000
AGENTFORGE_BACKEND_API_KEY=replace-with-the-same-key-configured-on-the-backend
```

`AGENTFORGE_BACKEND_API_KEY` 只在 Next.js 服务端读取，不要改成 `NEXT_PUBLIC_` 前缀，也不要提交真实密钥。

后端的 `AGENTFORGE_API_KEY` 必须与前端 `AGENTFORGE_BACKEND_API_KEY` 的值一致。若前后端运行在不同容器中，`AGENTFORGE_BACKEND_URL` 必须使用 Next.js 容器能够访问的后端服务地址，不能使用容器内部的 `127.0.0.1`。

## 本地运行

```powershell
pnpm install --frozen-lockfile
pnpm typecheck
pnpm lint
pnpm build
pnpm dev
```

默认前端地址为 `http://localhost:3000`。

## V2 API 代理

前端通过以下同源路径访问 Next.js 服务端代理：

| 前端路径 | 方法 | 后端 V2 路径 |
|---|---|---|
| `/api/builds` | POST | `/api/v1/agent-builds/v2` |
| `/api/builds/{id}` | GET | `/api/v1/agent-builds/v2/{id}` |
| `/api/builds/{id}/report` | GET | `/api/v1/agent-builds/v2/{id}/report` |
| `/api/builds/{id}/download` | GET | `/api/v1/agent-builds/v2/{id}/download` |
| `/api/builds/{id}/resume` | POST | `/api/v1/agent-builds/v2/{id}/resume` |

任务 ID 使用 32 位小写十六进制格式。构建状态由后端返回，前端按 `status` 和 `stage` 分别展示任务状态与当前研发阶段。

## 安全部署说明

当前后端 API Key 是服务间共享密钥，不是多用户身份认证。`sameOrigin` 检查主要用于限制浏览器跨站提交，不能代替登录、授权或请求限额。

**在公网开放工作台之前，必须在 Next.js 前面部署用户身份认证，并对创建构建、恢复构建等高成本操作实施用户级限流和配额。** 不要把后端 API Key 暴露到浏览器，也不要把 `.env.local` 提交到版本库。

## 当前前端范围

- 支持 V2 任务提交、状态轮询、报告原始 JSON 查看、ZIP 下载和恢复入口。
- 任务历史保存在当前浏览器的 `localStorage`，不是服务端的跨设备历史记录。
- 详细验收报告目前通过原始 JSON 接口查看；尚未提供逐用例的图形化报告页面。
