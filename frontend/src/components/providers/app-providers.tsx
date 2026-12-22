"use client";
import { useState, type ReactNode } from "react";
import { ThemeProvider } from "next-themes";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
export function AppProviders({ children }: { children: ReactNode }) {
  const [client] = useState(() => new QueryClient());
  return <ThemeProvider attribute="class" defaultTheme="light" enableSystem disableTransitionOnChange><QueryClientProvider client={client}>{children}</QueryClientProvider></ThemeProvider>;
}
