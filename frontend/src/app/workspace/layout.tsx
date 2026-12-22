import type {ReactNode} from "react";
import Link from "next/link";
import {AgentForgeLogo} from "@/components/brand/agentforge-logo";
import {ThemeToggle} from "@/components/theme/theme-toggle";
import "./workspace.css";
export default function Layout({children}:{children:ReactNode}){return <div className="af-work"><aside className="af-side"><AgentForgeLogo/><Link className="action primary" href="/workspace">＋ 新建研发任务</Link><nav aria-label="工作台导航"><Link href="/workspace">研发工作台</Link><Link href="/workspace/history">本机任务历史</Link><Link href="/">产品官网</Link></nav><small>本地开发环境 · v0.3.8</small></aside><div className="af-main"><header className="af-top"><span>研发工作台</span><ThemeToggle/></header>{children}</div></div>}
