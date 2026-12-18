
- [2. AI Agent 之間可以有什麼樣的互動](#2-ai-agent-之間可以有什麼樣的互動)
  - [2.1 互动方式有效性](#21-互动方式有效性)
  - [2.2 狼人杀](#22-狼人杀)
  - [2.3 剧本杀](#23-剧本杀)
  - [2.3 moltbook](#23-moltbook)


以下内容来自: [AI Agent - 2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf)
  
# 2. AI Agent 之間可以有什麼樣的互動

## 2.1 互动方式有效性
![](img/20261207161948.png)
+ 以论文[Scaling Large Language Model-based Multi-Agent Collaboration](https://arxiv.org/abs/2406.07155)为例
+ 这里可以用有向图来作为`Agent`之间互动的表示：每个`Node`都表示一个LLM的Agent，同时这个论文里，每个`Edge`也是一个Agent
+ [Scaling Large-Language-Model-based Multi-Agent Collaboration多智能体合作拓扑](https://zhuanlan.zhihu.com/p/705344203)


## 2.2 狼人杀
让`AI Agent`玩**狼人杀**： 
+ 网页：[Probing LLM Social Intelligence via Werewolf](https://werewolf.foaster.ai/)
+ 对应论文： [Werewolf Arena: A Case Study in LLM Evaluation via Social Deduction](https://arxiv.org/abs/2407.13943)
+ github链接： [google/werewolf_arena](https://github.com/google/werewolf_arena)
  + 看起来有点强化学习的意思了~


## 2.3 剧本杀
让`AI Agent`玩**剧本杀**
+ 论文： [MIRAGE: Exploring How Large Language Models Perform in Complex Social Interactive Environments](https://arxiv.org/abs/2501.01652)
+ Github: [lime728/MIRAGE](https://github.com/lime728/MIRAGE)


## 2.3 moltbook
让`AI Agent`社交
+ <https://www.moltbook.com/>
+ 分析`moltbook`中有多少人为痕迹： [The Moltbook Illusion: Separating Human Influence from Emergent Behavior in AI Agent Societies](https://arxiv.org/abs/2602.07432)

<img src="img/20261207164347.png" width="60%">

+ 发文频率很规律，说明是Agent自己的心跳机制；发文频率不规律，说明可能是人为操控
+ 结论就是： 大部分`moltbook`上的推文都是不规律的，也就是人为痕迹明显~


<img src="img/20261207164636.png" width="60%">

+ 大部分推文是没有比较长的深入对话的~
+ 以及最常提到自我意识和身份的agent，反而最少和其他agent互动~ 说明人类操作意识更明显