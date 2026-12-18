- [4. 处理超长输入-positional embedding](#4-处理超长输入-positional-embedding)
  - [4.1 原始的self-attention没有位置信息？](#41-原始的self-attention没有位置信息)
  - [4.2](#42)


以下内容来自: 
+ [深入模型內部架構：模型如處理超長輸入](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/pos.pdf)
+ [如何让 Transformer 知道输入 Token 的顺序？Absolute、Relative、RoPE、到没有 Positional Embedding](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=11)


# 4. 处理超长输入-positional embedding
## 4.1 原始的self-attention没有位置信息？
<img src="img/20261218094429.png" width="60%">

这个关于attention的计算图过程画的不错，留着


## 4.2 