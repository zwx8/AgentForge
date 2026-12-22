export const stages = ["需求分析", "架构设计", "源码生成", "隔离测试", "工程交付"];
export const capabilities = [
  { number: "01", title: "需求驱动的自主研发", description: "根据自然语言需求规划工程结构、接口和依赖，而不是拼装固定业务模板。" },
  { number: "02", title: "真实多文件源码", description: "按文件依赖关系生成业务代码、配置、测试与文档。" },
  { number: "03", title: "工程化验证", description: "结合静态分析、Docker 隔离测试和有限次数的修复。" },
  { number: "04", title: "可独立运行的交付", description: "通过验收后导出工程 ZIP，源码可下载并在独立环境中运行。" },
];
