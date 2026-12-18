- [4. 处理超长输入-positional embedding](#4-处理超长输入-positional-embedding)
  - [4.1 为什么需要位置信息(原始的self-attention没有位置信息？)](#41-为什么需要位置信息原始的self-attention没有位置信息)
  - [4.2 Absolute Positional Embedding](#42-absolute-positional-embedding)
    - [4.2.1 Sinusoidal Positional Embedding基本概念](#421-sinusoidal-positional-embedding基本概念)
    - [4.2.2 Sinusoidal Positional Embedding为什么可以体现相对位置\[体现为“固定旋转”（线性变换）\]](#422-sinusoidal-positional-embedding为什么可以体现相对位置体现为固定旋转线性变换)
  - [4.3 Relative Positional Embedding](#43-relative-positional-embedding)
  - [4.4 RoPE](#44-rope)
  - [4.5 Train short, test long](#45-train-short-test-long)
  - [4.6 No Positional Embedding?!](#46-no-positional-embedding)
- [X. 其他](#x-其他)


以下内容来自: 
+ [深入模型內部架構：模型如處理超長輸入](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/pos.pdf)
+ [如何让 Transformer 知道输入 Token 的顺序？Absolute、Relative、RoPE、到没有 Positional Embedding](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=11)


# 4. 处理超长输入-positional embedding
## 4.1 为什么需要位置信息(原始的self-attention没有位置信息？)
<img src="img/20261218094429.png" width="60%">

这个关于attention的计算图过程画的不错，留着

<img src="img/20261218125551.png" width="60%">

对于`self-attention`来说，如果把输入的位置交换了，对输出$o_D$也不会有任何影响
+ 比如把`A`和`C`顺序交换了
+ 不会影响权重计算(`qk`内积)，也不会影响softmax加权求和，也不会影响结果

>[!TIP]
> 所以真的需要位置信息吗？
>+ 从普通的NLP来说，情节/逻辑只需要前后，并不需要很精确的位置
>+ 我是猪 猪是我  并不是顺序导致的问题，是语义/主谓宾导致的
>+ 山东人著名的倒装句： 你要买点啥吗？等会  → 你等会要买点啥吗？
>+ **重要的不是位置，是语义/逻辑**
>+ 因为xxx，所以xxx; 既然xxx, 但是xxx; 不是xxx, 而是xxx
>+ 本质上从语言的角度来看，并不是位置影响内容意思，而是逻辑/意义影响的
>+ **前缀只是换了个顺序，就无法cache hit匹配，就要重新计算，这很不合理**
>+ 语言明明是一种很灵活的东西~
>+ `白日依山尽，黄河入海流` 这句话中，尽在入的哪里,人都是要反应一会的，**人并不会特地去记语言的位置**

## 4.2 Absolute Positional Embedding

### 4.2.1 Sinusoidal Positional Embedding基本概念

<img src="img/20261218132049.png" width="60%">

+ 就是原始的`transformer`网络里的`pos_embed`, 直接新创建一个向量作为位置向量，每个token都有一个位置向量，然后把这个位置向量和词嵌入相加，得到包含位置信息的`word_embed`
+ 这样的话，`A`和`C`换了位置之后， 送入`self-attention`之后得到的值就不同了，就有了位置信息的差异~
+ 关于$p_0$这些位置向量的构建，最经典的就是`transformer`网络里构建方式，即:
  + Positional Encoding: `sine and cosine`
  + 原文里的公式是:

$$
\begin{align}
PE_{(pos, 2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
PE_{(pos, 2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{align}
$$

![](img/20261218132103.png)
+ [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
+ `Sinusoidal Positional Embedding`，`Sinusoidal`就是正弦的意思
+ 上图中$p_0, p_1, p_2, p_3, p_4$的$d$用来表示这个位置向量的长度，
  + 即: $p_0$是一个$d$维向量
  + 同时，$p_0[i]$表示$p_0$这个$d$维向量的第$i$个分量
+ 原文里的公式没上图里给的清楚，所以构建`pos_embed`的时候是偶数位用`sin`, 奇数位用`cos`来赋值的
  + 上图公式里的$k$就表示是第几个位置，$k$越大，则输入这个公式的弧度值就越大 ($y = sin x$中的$x$默认是弧度（radians）)
+ 左半图:
  + 右侧上面表示所有位置的第0维的样子， `sin`图像
  + 右侧下面表示所有位置的第1维的样子, `cos`图像
+ 右半图:
  + 类似的，也是表示所有位置的第10维的样子, `sin`图像
  + 但是很明显 0维和10维的图像不一样，因为周期不同，sin里的自变量值不同~

之前其实看过这个`wpe`的嵌入的样子
+ 在[code\gpt2\10_gpt.ipynb](../../code/gpt2/10_gpt.ipynb)的 **## 参数可视化** 部分
+ 详见: [## 2.2 gpt2的wpe可视化](../../md/10_复现GPT-2.md#22-gpt2的wpe可视化)

---

![](img/20261218132144.png)
左半图：
+ 把`transformer`里的`wpe`全都画出来之后的样子
+ 横轴表示pos，纵轴表示每个pos的向量的维度
+ 所以每行的值如果画成折线图其实就是 `sin/cos`函数
+ 同时由于公式的特性，从维度0到维度120，维度0的一行，对比 后面维度120的一行，可以看到，频率在变低，周期在变长~

右半图：
+ 一般`pos_embed`都是偶数，所以对于每个位置`pos/k`来说，有一个`2i`,就一定会有个`2i+1`， 而这个$i$分别会被用在`sin`和`cos`公式里
+ 左边的公式，sin和cos里的内容都是基于$i$的 → 一个$i$会产生一个向量
  + 画在二维平面上，就是个向量
  + 随着$k$的变化(即: $i$不变，$k$进行变化)，这个向量就会在坐标轴上进行旋转
+ 关于转一圈需要多少个$k$, 即经过多少个位置循环一圈，可以计算一下, 根据
  $$\frac{k}{10000^{2i/d}}=2\pi$$
+ 则
  $$
  \begin{align}
    k &= 2\pi * 10000^{2i/d}\\
    d &= 128\\
    i &=0, 1, ..., \frac{d}{2}-1 = 0，..., 63\\
  \end{align}
  $$
+ 则当`i=0`(对应第0和1维)，`k = 2*math.pi*10000**0 = 2*math.pi`≈ 6.3， 也就是对于第`0`维和第`1`维，每`6`个位置就转了一圈
+ 当`i=32`(对应第64和65维)，`k = 2*math.pi*10000**(64/128) = 2*math.pi*10000**0.5`≈ 628.3， 也就是对于第`64`维和第`65`维，每`628`个位置才转了一圈
+ 当`i=63`(对应第126和127维)，`k = 2*math.pi*10000**(126/128) `≈ 54410， 也就是对于第`126`维和第`127`维，每`54410`个位置才转了一圈
  
```bash
In [1]: import math
In [2]: 2*math.pi
Out[2]: 6.283185307179586
In [3]: 2*math.pi*10000**0.5
Out[3]: 628.3185307179587
In [4]: 2*math.pi*10000**(126/128)
Out[4]: 54410.14313077674
```

没有找到老师这部分内容的出处来源，可能是老师自己画的
+ [Transformer升级之路：1、Sinusoidal位置编码追根溯源](https://kexue.fm/archives/8231)
  + 我还是更喜欢知乎的排版: [Transformer升级之路：1、Sinusoidal位置编码追根溯源](https://zhuanlan.zhihu.com/p/359500899)
+ 网上可以看到的关于旋转的解释，基本都是和`RoPE`或者`相对位置嵌入`相关的

---

<img src="img/20261218132204.png" width="60%">

+ 所以对于每个维度，随着$k$位置/pos的变化
  + 维度小的，转一圈的速度就快，如上图的左图, dim=0,1
  + 维度中间的，转一圈的速度也还比较快，如上图的中间， dim=10,11
  + 维度太大的，转一圈的速度就很慢，如上图右边， dim=100，101
+ 所以这就很像一个时钟，小的就是秒针，中间的是分针，大的是时针

每两个数值构成一个指针，那么**原始的transformer有128维度，就是64个指针，随机排列，就能够唯一确定一个pos在空间中的位置**！

---

### 4.2.2 Sinusoidal Positional Embedding为什么可以体现相对位置[体现为“固定旋转”（线性变换）]
![](img/20261218132226.png)
+ 为什么`transformer`要选择`Sinusoidal Positional Embedding`作为编码方案呢
+ 虽然上面那个旋转的指针系统看着不错，确实可以通过使用向量的方式唯一定位一个位置

原始的`Transformer`论文中，关于`position embedding`, 有以下内容：
>[!NOTE]
> We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$.
+ 这部分的意思就是: **将`位置偏移`理解为`向量空间中“固定线性变换（旋转）`**

参考：
+ [Transformers 中，词向量的排列本身就包含了位置信息，为什么还需要位置编码？ - 巧睿奇AI的回答 - 知乎](https://www.zhihu.com/question/647150549/answer/3520531981)
  + 虽然是写死的绝对位置编码，但却巧妙的捕捉到了相对位置关系
+ [我在哪里？位置编码，从正弦到 RoPE](https://gangliao.ai/books/attention-from-scratch/zh/positions/?spm=a2ty_o01.29997173.0.0.e3e3c921Zj9TD1)
  + 这里有个时钟的动图，画的挺好的

![](img/20261218132253.png)

![](img/20261218132308.png)

![](img/20261218132325.png)

![](img/20261218132338.png)

## 4.3 Relative Positional Embedding

![](img/20261218132349.png)
+ [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)

![](img/20261218132451.png)
+ [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)

## 4.4 RoPE
+ [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

## 4.5 Train short, test long


## 4.6 No Positional Embedding?!


# X. 其他


