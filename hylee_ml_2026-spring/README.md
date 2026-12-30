
- [1. 基本链接](#1-基本链接)
- [2. 学习进度记录](#2-学习进度记录)

## 1. 基本链接
链接
+ 视频：[~~（B站首推）2026李宏毅智能体【AI Agent】系列课程全集，公认体验感最好的入门课程！--人工智能/机器学习/深度学习/大模型/LLM~~](https://www.bilibili.com/video/BV1o3wvzUEDD/?spm_id_from=333.337.search-card.all.click&vd_source=1019ffdc843339404e9df6ae52ff9e77)
  + 这个视频不对
+ 看这个： [【4K画质精修】李宏毅 机器学习 2026 春季｜《机器学习 2026 Spring》全套课程完整版](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=4)
+ ppt/pdf/课程大纲: [ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)

在看上述视频的时候，中间可能会需要前置知识的视频，来自:
+ [【4K画质精修】李宏毅 机器学习 2025 秋季｜《生成式AI与机器学习导论 2025 FALL》全套课程完整版](https://www.bilibili.com/video/BV1PSEM62EU6/?spm_id_from=333.337.search-card.all.click&vd_source=1019ffdc843339404e9df6ae52ff9e77)
+ 这个和课程安排的内容是完全对应的
+ ppt/pdf/课程大纲: [ML 2025 FALL](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)


其他资料：
+ [《从零开始构建智能体》](https://hello-agents.datawhale.cc/#/)
+ [AI代理的上下文工程：构建Manus的经验教训](https://manus.im/zh-cn/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
+ [anthropic-Building effective agents](https://www.anthropic.com/research/building-effective-agents)
+ Claude Code也为load自定义的skill提供了很丰富的文档说明：[skills#getting-started](https://code.claude.com/docs/en/skills#getting-started)
  + 以及一个pdf文档: [The Complete Guide to Building Skills for Claude](https://resources.anthropic.com/hubfs/The-Complete-Guide-to-Building-Skill-for-Claude.pdf)
  + 中文社区也有对应翻译: [知乎、The Complete Guide to Building Skills for Claude](https://zhuanlan.zhihu.com/p/2024791391767724074)


## 2. 学习进度记录

记录里使用`Caution`来标注一些疑问，思考/可能的创新/改进方向

|md序号|课程|时间|主要内容|
|---|---|---|---|
|1|以 OpenClaw 為例介紹 AI Agent 的運作原理| 2026.11.30~12.2| - 企微/workbuddy/OpenClaw等的Skill<br/>- Context Engineering上下文工程<br/>- Cron Job排班和心跳机制<br/>- DeepWiki.com和Zread.ai|
|2-1|AI Agent(1/3)	Context Engineering 基本概念解說|2026.12.3~12.7| `Context Engineering`基本概念解说和各种演进变体|
|2-2|AI Agent(2/3)	AI Agent 之間可以有什麼樣的互動| 2026.12.7~12.7| AI Agent之间的互动~娱乐性比较强|
|2-3|AI Agent(3/3) 對於工作帶來的衝擊 - 以學術研究為例|2026.12.8~12.8|AI Agent的科研全流程，从idea到review|
|3|加快語言模型生成速度 (1/2)：Flash Attention|2026.12.11~12.14|
|3|加快語言模型生成速度 (2/2)：KV Cache|2026.12.14~12.18|- **prefill和decode过程详解**<br/>- 为什么只有kv cache，没有q cache<br/>- transformer版本代码冗余<br/>- 单独把网页中某个选中的元素放在一个新页面上|
|4|深入模型內部架構：模型如何處理超長輸入(Positional Embedding)|2026.12.18~ 12.24|- Sinusoidal Positional Embedding建模相对位置关系的有效性<br/>- 为什么是两维旋转，而不是整个向量一起旋转?<br/>- 为什么二维中多个旋转矩阵相乘等于角度相加<br/>- 位置推理，顺序感知... <br/>- rope实操(RoPE不保证相对距离越远，注意力权重越小)  |
|5|如何教育模型 - Harness Engineering|2026.12.24~12.30|- Code2Video类的研究<br/>- Harness系统里的`Agents.md`怎么写<br/>- 为AI Agent创建适配的CLI<br/>- LLM自蒸馏(自动进化)<br/>- harness自动进化
|5|如何教育模型 - Self-Correction|2026.12.30~|
|6|模型的自我成長 - 1 Self-Improving|
|6|模型的自我成長 - 2	Self-Improving|
