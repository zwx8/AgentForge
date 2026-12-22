import type { Metadata } from "next";
import type { ReactNode } from "react";
import { AppProviders } from "@/components/providers/app-providers";
import "./globals.css";
import "./agentforge.css";
export const metadata: Metadata = { title: "AgentForge — AI Agent 自主研发平台", description: "从自然语言需求到可独立运行的 AI Agent 工程。", icons: { icon: "/icon.svg" } };
export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="zh-CN" suppressHydrationWarning><body><AppProviders>{children}</AppProviders></body></html>;
}
