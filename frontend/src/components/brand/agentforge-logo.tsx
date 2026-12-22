import Link from "next/link";
export function AgentForgeLogo() {
  return (
    <Link href="/" className="brand" aria-label="AgentForge 首页">
      <svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">
        <path d="M9 2 Q19 1 28 3 Q34 4 34 11 L33 27 Q33 34 26 34 L9 33 Q2 32 2 25 L3 10 Q3 3 9 2Z" fill="#7c43cb" stroke="#423025" strokeWidth="2.3"/>
        <path d="M8 25 L17.8 8.5 L27 25 M12 19 L23 18.8" stroke="#fff9e8" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" fill="none"/>
        <path d="M5 11 L7 6 M29 26 L30 29" stroke="#c49af4" strokeWidth="1.3" strokeLinecap="round"/>
      </svg>
      <span>AgentForge</span>
    </Link>
  );
}
