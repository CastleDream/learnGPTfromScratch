- [5. Self-Correction](#5-self-correction)
  - [5.1 概念说明](#51-概念说明)
  - [5.2 修改推理过程(Inference)](#52-修改推理过程inference)
    - [5.2.1 Contrastive Decoding](#521-contrastive-decoding)
    - [5.2.2 Decoding by Contrasting Layers (DoLa)](#522-decoding-by-contrasting-layers-dola)
    - [5.2.3 Layer Contrastive Decoding (LayerCD)](#523-layer-contrastive-decoding-layercd)
    - [5.2.4 Instruction Contrastive Decoding (ICD)](#524-instruction-contrastive-decoding-icd)
    - [5.2.5 Context-aware Decoding (CAD)](#525-context-aware-decoding-cad)
  - [5.3 修改harness](#53-修改harness)
  - [5.4 修改model parameters(Reasoning)](#54-修改model-parametersreasoning)
- [X.其他](#x其他)


以下内容来自: 
+ ppt的pdf文件：
  + [如何教育模型 - 2 Self-Correction](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf)
+ 视频: 
  + [AI 能自我修正吗？从 decoding、workflow 到 reasoning 的技术发展整理](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)


# 5. Self-Correction

这其实就是: [5_如何教育模型(harness).md](5_如何教育模型(harness).md)中提到的： `没有环境和人的反馈，完全通过模型自己的思考，就知道该怎么做`

## 5.1 概念说明

<img src="img/20261230095935.png" width="60%">

+ 第一行，如果有人负责纠正错误/给反馈，那么`AI Agent`大部分时候是可以改正的
+ 第二行，是否可以在没有人力介入的情况下，`AI Agent`自己发现错误并改正

之前也有类似的视频说到：`LLM`模型可以自我反省
+ B站视频链接：[【生成式AI】ChatGPT可以自我反省!](https://www.bilibili.com/video/BV1AV4y1C767/?spm_id_from=333.337.search-card.all.click&vd_source=1019ffdc843339404e9df6ae52ff9e77)
+ B站视频链接：[《生成式AI时代下的机器学习 2025 Spring》第七讲：DeepSeek-R1 这类大型语言模型是如何进行「深度思考」（Reasoning）的？](https://www.bilibili.com/video/BV1EJM96BESq/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)
  + 本次的内容大部分是这个视频的延伸~

## 5.2 修改推理过程(Inference)

![](img/20261230100006.png)
修改推理过程基本的思想：
+ 正常的前向计算/推理过程，就是
  1. 直接把输入(蓝色方块)送到`Transformer`类的网络中，然后网络输出一个概率分布，对这个概率分布进行sample，得到next token(粉色方框)
  2. 把刚刚得到的next token(粉色方框)加入到输入中去，继续前向，得到另一个概率分布，继续sample，再得到next token(绿色方框)
  3. 就这样循环~
+ 


+ [The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734)
+ 

<img src="img/20261230105241.png" width="48%">

+ [TruthX: Alleviating Hallucinations by Editing Large Language Models in Truthful Space](https://arxiv.org/abs/2402.17811)

### 5.2.1 Contrastive Decoding

<img src="img/20261230105330.png" width="60%">

+ [Contrastive Decoding: Open-ended Text Generation as Optimization](https://arxiv.org/abs/2210.15097)
  
![](img/20261230105016.png)


<img src="img/20261230105138.png" width="48%">

---

### 5.2.2 Decoding by Contrasting Layers (DoLa)

<img src="img/20261230105940.png" width="60%">

+ 这里其实先复习了一下之前: [hylee_ml_2025-fall/md/3_解剖大语言模型.md#8-logit-lens](../../hylee_ml_2025-fall/md/3_解剖大语言模型.md#8-logit-lens)里的内容

---

下图来自：[DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/abs/2309.03883)

<img src="img/20261230110138.png" width="60%">

+ Figure 3: The illustration of how dynamic premature layer selection works.


### 5.2.3 Layer Contrastive Decoding (LayerCD)

图自： [Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding](https://arxiv.org/abs/2509.25177)

<img src="img/20261230110322.png" width="60%">

+ Figure 2: Overview of Layer Contrastive Decoding (LayerCD). The main idea is to factor out hallucinations by contrasting output distributions derived from different levels of visual features, specifically those from the shallow and deep layers of the vision encoder, respectively.

### 5.2.4 Instruction Contrastive Decoding (ICD)

<img src="img/20261230125748.png" width="60%">

+ [Instructive Decoding: Instruction-Tuned Large Language Models are Self-Refiner from Noisy Instructions](https://arxiv.org/abs/2311.00233)
+ [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding](https://arxiv.org/abs/2403.18715)

### 5.2.5 Context-aware Decoding (CAD)

<img src="img/20261230131458.png" width="50%">

+ [Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739)

## 5.3 修改harness

## 5.4 修改model parameters(Reasoning)


# X.其他