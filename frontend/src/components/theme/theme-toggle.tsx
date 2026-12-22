"use client";
import { useSyncExternalStore } from "react";
import { useTheme } from "next-themes";
const subscribe = () => () => {};
const clientSnapshot = () => true;
const serverSnapshot = () => false;
export function ThemeToggle() {
  const { theme, setTheme } = useTheme();
  const mounted = useSyncExternalStore(subscribe, clientSnapshot, serverSnapshot);
  return (
    <div className="theme-switch" role="group" aria-label="主题设置">
      {[["light", "浅色"], ["dark", "深色"], ["system", "系统"]].map(([value, label]) => (
        <button key={value} type="button" aria-pressed={mounted && theme === value} onClick={() => setTheme(value)}>{label}</button>
      ))}
    </div>
  );
}
