import Link from "next/link";
import { AgentForgeLogo } from "@/components/brand/agentforge-logo";
import { ThemeToggle } from "@/components/theme/theme-toggle";
import { stages, capabilities } from "@/lib/constants";

const stageDetails = [
  "理解目标与约束", "规划模块与依赖", "编写完整业务代码", "验证、测试与修复", "打包可运行工程",
];
const stageArt = ["analysis", "architecture", "coding", "testing", "delivery"];

export default function Home() {
  return (
    <div className="crayon-home">
      <header className="site-header">
        <div className="shell nav">
          <AgentForgeLogo />
          <nav aria-label="主导航">
            <a href="#capabilities">平台能力</a>
            <a href="#workflow">研发流程</a>
            <a href="#delivery">工程交付</a>
          </nav>
          <div className="nav-actions">
            <ThemeToggle />
            <Link className="action primary" href="/workspace">进入工作台 →</Link>
          </div>
        </div>
      </header>
      <main>
        <section className="hero" aria-labelledby="hero-title">
          <div className="hero-scenery" aria-hidden="true">
            <span className="doodle doodle-sun" />
            <span className="doodle doodle-cloud cloud-left" />
            <span className="doodle doodle-cloud cloud-right" />
            <span className="doodle doodle-house" />
            <span className="doodle doodle-dino" />
            <span className="hero-hills" />
          </div>
          <div className="shell hero-content">
            <span className="eyebrow">✧ AI Agent 自主研发与工程化平台</span>
            <h1 id="hero-title">
              <span className="headline-paper">从一个想法</span><br />
              <span className="headline-paper headline-accent">到完整的 AI Agent 工程</span>
            </h1>
            <p className="hero-copy">描述你的需求，让 AgentForge 自主规划、设计架构、编写源码、执行测试，并交付可独立运行的工程。</p>
            <div className="hero-actions">
              <Link className="action primary" href="/workspace">开始自主研发 →</Link>
              <a className="action secondary" href="#workflow">了解研发流程</a>
            </div>
            <section className="engine" id="workflow" aria-label="研发流程示意">
              <div className="notebook-rings" aria-hidden="true">
                {Array.from({ length: 6 }, (_, index) => <i key={index} />)}
              </div>
              <div className="engine-top">
                <span className="engine-spark" aria-hidden="true">✧ ☆</span>
                <h2>AUTONOMOUS DEVELOPMENT ENGINE</h2>
                <span className="engine-tag">流程示意</span>
              </div>
              <ol className="stage-grid">
                {stages.map((stage, index) => (
                  <li className={`stage stage-${index + 1}`} key={stage}>
                    <div className="stage-title"><span className="stage-number">0{index + 1}</span><strong>{stage}</strong></div>
                    <span className={`stage-art art-${stageArt[index]}`} aria-hidden="true" />
                    <p>{stageDetails[index]}</p>
                  </li>
                ))}
              </ol>
              <div className="engine-bottom">
                <span className="engine-car" aria-hidden="true" />
                <span className="engine-road" aria-hidden="true" />
                <p className="engine-note">模型驱动的通用研发流程 · 非固定业务模板</p>
                <span className="engine-crayons" aria-hidden="true" />
              </div>
            </section>
          </div>
        </section>
        <section className="shell section" id="capabilities">
          <span className="section-label">CAPABILITIES / 平台能力</span>
          <h2>不只是生成代码，而是研发工程</h2>
          <div className="capability-grid">
            {capabilities.map((item, index) => (
              <article className={`capability capability-${index + 1}`} key={item.number}>
                <span className="capability-number">{item.number}</span>
                <span className={`capability-art art-${stageArt[[0, 2, 3, 4][index]]}`} aria-hidden="true" />
                <h3>{item.title}</h3>
                <p>{item.description}</p>
              </article>
            ))}
          </div>
        </section>
        <section className="shell section" id="delivery">
          <div className="delivery">
            <span className="delivery-art art-delivery" aria-hidden="true" />
            <div>
              <span className="section-label">ENGINEERING DELIVERY / 工程交付</span>
              <h2>你的工程，由你掌控。</h2>
              <p>获取业务源码、测试、依赖声明与使用文档。实际交付质量以任务验收结果为准。</p>
            </div>
            <Link className="action primary" href="/workspace">进入研发工作台 →</Link>
          </div>
        </section>
      </main>
      <footer className="shell footer"><AgentForgeLogo /><span>AI Agent 自主研发与工程化平台</span></footer>
    </div>
  );
}
