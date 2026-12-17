"""
[huggingface/src/transformers/models/gpt2/modeling_gpt2.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py)
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
https://github.com/karpathy/nanoGPT/blob/master/model.py

在 `transformers`-v2.4.0版本的时候，早期的库看着真干净啊~
+ [transformers-v2.4.0: src/transformers/configuration_gpt2.py](https://github.com/huggingface/transformers/blob/v2.4.0/src/transformers/configuration_gpt2.py)
+ [transformers-v2.4.0: src/transformers/modeling_gpt2.py](https://github.com/huggingface/transformers/blob/v2.4.0/src/transformers/modeling_gpt2.py)
这两个代码其实和`Andrej Karpathy`讲的基本一样了

其实这部分视频课程对应的代码在: https://github.com/karpathy/build-nanogpt youtubu原始视频链接下面有写，但是字太多了，没注意到
还是在  2024年6月11日这个新闻里看到的[Karpathy最新四小时视频教程：从零复现GPT-2，通宵运行即搞定](https://www.thepaper.cn/newsDetail_forward_27688222)

不直接用transformers库的GPT2LMHeadModel，而是自己实现一个简单的GPT2模型，方便后续修改和调试。
1. 确保可以加载OpenAI开源的gpt2模型权重
2. 用自己训练的数据去训练新的模型权重，确保可以超过原始的gpt2模型

可以对照之前加载的gpt2的模型看看每层的变量叫什么

# 两个嵌入层
transformer.wte.weight torch.Size([50257, 768])
transformer.wpe.weight torch.Size([1024, 768])

# 这里应该有个list, 因为不是string索引,而是数字索引了
transformer.h.0.ln_1.weight torch.Size([768])
transformer.h.0.ln_1.bias torch.Size([768])
transformer.h.0.attn.c_attn.weight torch.Size([768, 2304])
transformer.h.0.attn.c_attn.bias torch.Size([2304])
transformer.h.0.attn.c_proj.weight torch.Size([768, 768])
transformer.h.0.attn.c_proj.bias torch.Size([768])
transformer.h.0.ln_2.weight torch.Size([768])
transformer.h.0.ln_2.bias torch.Size([768])
transformer.h.0.mlp.c_fc.weight torch.Size([768, 3072])
transformer.h.0.mlp.c_fc.bias torch.Size([3072])
transformer.h.0.mlp.c_proj.weight torch.Size([3072, 768])
transformer.h.0.mlp.c_proj.bias torch.Size([768])
transformer.h.1. 
...
transformer.h.11.mlp.c_proj.weight torch.Size([3072, 768])
transformer.h.11.mlp.c_proj.bias torch.Size([768])
transformer.ln_f.weight torch.Size([768])
transformer.ln_f.bias torch.Size([768])
lm_head.weight torch.Size([50257, 768])
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com" # 设置 HuggingFace 官方推荐的国内镜像源 (hf-mirror)
os.environ["HF_HOME"] = "E:/learnGPT/learnGPTfromScratch/other"  # 如果需要指定本地缓存路径（建议大模型单独指定目录，避免占满系统盘）
# DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "hellaswag")
DATA_CACHE_DIR = "code/gpt2/hellaswag"

import os
from datasets import load_dataset, Dataset
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import time
from hellaswag import render_example, get_most_likely_row

# @dataclass 自动生成类中那些重复的“样板代码”（Boilerplate code），让你用最简洁的方式定义数据结构
# 会在类创建时，自动根据你定义的类属性（带有类型注解的变量），自动生成 __init__、__repr__ 和 __eq__ 方法。 代码量减少了 80% 以上，而且不易出错。
@dataclass
class GPT2Config:
    """ 
        https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/configuration_gpt2.py
        这里给了配置参数
        https://github.com/openai/gpt-2/blob/master/src/model.py
        原始的openai的实现也很精简
    """
    block_size: int = 1024
    vocab_size: int = 50257 # gpt2论文里给了
    n_layer: int = 12  # gpt2论文里给了
    n_head: int = 12  # 
    n_embed: int = 768 # gpt2论文里给了


class CasualSelfAttention(nn.Module):
    """
        这部分参考以前的 code/zero_gpt/bigram.py 里实现的多头注意力机制
        去看这部分实现就记得了
        https://github.com/karpathy/nanoGPT/blob/master/model.py
        transformer.h.0.attn.c_attn.weight torch.Size([768, 2304])
        transformer.h.0.attn.c_attn.bias torch.Size([2304])
        transformer.h.0.attn.c_proj.weight torch.Size([768, 768])
        transformer.h.0.attn.c_proj.bias torch.Size([768])
        所以attn里只有 c_attn和c_proj两个线性层
        c_attn 前缀 c 代表 Conv1D（也有解释为 Combined，因为合并了 Q/K/V 的计算），attn 代表 attention
        c_proj 前缀 c 代表 GPT-2 原始代码中使用的 Conv1D 操作，proj 代表 projection（投影）
    """
    def __init__(self, config):
        super().__init__()
        assert config.n_embed % config.n_head==0  # 要把这个维度均分到每个head上去
    
        # key,query,value的线性变换矩阵，注意这里是一次性生成的，后面会切分成多头
        # key,query,value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embed, 3*config.n_embed) 

        # MultiHead(Q, K, V ) = Concat(head1, ..., headh)WO
        self.c_proj = nn.Linear(config.n_embed, config.n_embed) 
        self.c_proj.residual_scale_init = 1 # 准备对残差连接的初始化进行优化
        # 在 Python 中，默认情况下类的实例是可以动态添加属性的。这是因为实例的属性通常存储在一个字典 __dict__ 中。
        # 只有当类中显式定义了 __slots__ 时，才会限制动态添加属性（通常是为了节省内存）。

        self.n_embed = config.n_embed
        self.n_head = config.n_head

        # 这里命名为bias，但是本质是mask的作用，只是为了和openai/hf的实现保持一致
        # self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1,1,config.block_size, config.block_size))
        # self.register_buffer("bias", torch.tril(torch.ones(1, 1, config.block_size, config.block_size)))
        # torch.tril不是只能接受2d输入的， 
        # torch.tril 完美支持多维张量。规则：它总是把输入张量的最后两个维度视为矩阵的行和列，而将前面的所有维度视为 Batch 维度，并对每一个 Batch 独立执行下三角操作。

    def forward(self,x):
        B,T,C = x.size() # batchsize, sequence length, embedding dimensionality(n_embed)
        # calculate query, key, values for all heads in batch 
        # and move head forward to be the batch dim
        # nh is "number of heads",  hs is "head size", 
        # C(number of channels) = nh*ns =  embedding dimensionality(n_embed)
        # eg. in GPT-2(124M), n_head=12, ns = 64 → nh*hs= 768 channel in the Transformer
        qkv = self.c_attn(x) # (B,T,C)*(C, 3C) = (B,T,3C)
        q,k,v = qkv.split(self.n_embed, dim = 2) # 沿着dim=2，每隔n_embed切一次
        # 等价于之前的
        # k = self.key(x)        # k(B,T,head_size)
        # q = self.query(x)      # q(B,T,head_size)
        # v = self.value(x) 
        
        # 人工把一个qkv从1个head分成了n_head, 最后在nh上合并，就好了
        # 不像以前是定义好单头，再self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])构成多头
        # 这里交换位置是为了让pytorch可以把nh也当做和B一样的batch维度，
        # 而只对后面两个维度进行矩阵计算，这样后面的计算就是可以并行的
        k = k.view(B,T,self.n_head,C//self.n_head).transpose(1,2) # (B,nh,T,ns)
        q = q.view(B,T,self.n_head,C//self.n_head).transpose(1,2) 
        v = v.view(B,T,self.n_head,C//self.n_head).transpose(1,2) 

        # attention(materializes the large(T,T)matrix for all the queries and keys)
        # softmax(QK^T/(dk**0.5))V
        # q和k是矩阵乘法，(T,ns)@(ns,T)→(T,T)
        # att = (q@k.transpose(-2,-1))*(k.size(-1))**(-0.5)

        # att = (q@k.transpose(-2,-1))*(1/math.sqrt(k.size(-1))) #(B,nh,T,T)
        # att = att.masked_fill(self.bias[:,:,:T,:T]==0,float('-inf'))   ### ❗❗❗❗❗这里是 -inf 是负无穷 实际输入的T肯定不会超过config.block_size，所以这里self.bias初始化用block_size也没问题
        # att = F.softmax(att, dim = -1)
        # y = att@v  #(B,nh,T,T)@(B,nh,T,ns)=(B,nh,T,ns)
        # 用这句代替上面四句计算Attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B,nh,T,ns)
        
        # re-assemble all head outputs side by side 重新组装所有head的输出
        y = y.transpose(1,2).contiguous().view(B,T,C)  # (B,nh,T,ns)→(B,T,nh,ns)→(B,T,C)

        # MultiHead(Q, K, V ) = Concat(head1, ..., headh)WO
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    """
     FFN(x) = max(0, xW1 + b1)W2 + b2
     The dimensionality of input and output is dmodel = 512, and the inner-layer has dimensionality
dff = 2048.
    """
    def __init__(self, config:GPT2Config):
        """
            这里线性层维度有点问题，去看 
            10_复现 GPT-2.md## 3.2 TensorFlow vs huggingface(pytorch)历史差异
            Huggingface的实现用的是自定义的Conv1D
        """
        super().__init__()
        self.c_fc = nn.Linear(config.n_embed, 4*config.n_embed)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4*config.n_embed, config.n_embed)
        self.c_proj.residual_scale_init = 1   # 准备对残差连接的初始化进行优化
    
    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config:GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embed)
        # config 仅作为 __init__ 方法的局部参数。初始化完成后，config 对象如果没有被其他地方引用，就会被垃圾回收，实例内部不保留对它的引用。
        self.attn = CasualSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embed)
        self.mlp = MLP(config)
        # 注意力机制的作用: 完成输入的序列之间的信息交换，token之间的依赖关系建模
        # 本质是一种 aggregation function(聚合函数)/pooling function/weighted sum function(加权求和函数)/reduce operation(归约操作)
        # MLP的作用：独立作用于每个token，token之间没有信息交换，主要是对每个token的特征进行非线性变换，增加模型的表达能力
        # Attention: reduce归约操作，MLP: map映射操作，都是对token的特征进行变换，Attention是token之间的特征变换，MLP是token自身的特征变换
        # 从这个角度考虑，Transformer本质就是对MapReduce这种模式的反复应用
        # MapReduce 最初是 Google 提出的一种分布式计算编程模型，其核心思想是将复杂的计算拆解为两个基本操作：
        # Map（映射）：对输入数据集里的每一个元素独立地应用一个函数，生成中间结果。核心特征是 “并行、独立、无状态交互”。
        # Reduce（归约）：将 Map 阶段产生的、具有某种关联（如相同 Key）的中间结果聚合在一起，应用一个聚合函数，生成最终结果。核心特征是 “跨元素的信息交互与汇总”。
    
    def forward(self, x):
        # 注意，这里的残差是Attention/FFN之前，到Norm层之后的
        # residual pathway has normalization inside them
        # 这样设计可以让反向的顶层的梯度直接流入输入端的词元，保持一个干净的残差流
        # 这种是 pre-norm 的设计，和 post-norm 的设计不同，post-norm 是在残差之后再做norm
        x = x + self.attn(self.ln_1(x))  
        x = x + self.mlp(self.ln_2(x))
        return x

import inspect 
class GPT2(nn.Module):
    """
        为了保证可以顺利加载gpt2的权重，GPT2模型的结构和参数需要和原始的GPT2模型保持一致。

        https://github.com/openai/gpt-2/blob/master/src/model.py
        原始的openai的实现也很精简 没有引用乱七八糟的库 174行
        
        而hf的实现不仅引入了很多其他脚本，而且单纯模型文件就有1131行，老师讲课时间的那个原始版本有2k多行
        https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py#L75
        https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/configuration_gpt2.py
    """
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        # 将 config 赋值给了 self.config，使其成为实例的属性。这意味着在整个 Block 实例的生命周期内，都可以随时通过 self.config 访问配置信息。
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(self.config.vocab_size, self.config.n_embed),
            wpe = nn.Embedding(self.config.block_size, self.config.n_embed),
            h = nn.ModuleList(Block(config) for _ in range(self.config.n_layer)),
            ln_f = nn.LayerNorm(self.config.n_embed) 
        ))
        # weight (torch.Tensor) – the learnable weights of the module of shape (out_features,in_features)
        # https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html
        self.lm_head = nn.Linear(self.config.n_embed, self.config.vocab_size, bias = False)
        # https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py#L636
        # 这里lm_head确实用的是nn.Linear, 而mlp里用的是自定义的Conv1D

        # 对照论文的话，其实模型的基本框架很简单，就是这里的 self.transformer + self.lm_head
        # 之后就是去实现Block就可以

        # weight sharing
        self.transformer.wte.weight  = self.lm_head.weight
        # 直接把 lm_head的权重指向了wte的权重，这样就实现了weight sharing，但是wte的旧值就消失了(旧权重的指针就是野指针了，python会清理的)

        # wte.weight和lm_head.weight的维度都是 (50257, 768)， gpt2模型是124M参数
        # 50257*768/124M = 50257*768/124000000=0.311 所以节省了30%的参数量
        # 但是由于训练的单步时间主要由三部分组成：前向传播 + 反向传播 + 优化器更新。
        # 所以共享/不共享权重并不影响训练时间~ 主要影响的是训练时的存储占用

        # 这里这个初始化写不写都可以，gpt2的初始化其实很一般，还不如pytorch默认的呢，
        # 详见：  md\10_复现 GPT-2.md## 3.10 gpt2初始化问题(Layernorm)
        self.apply(self._init_weights) # 这里的apply是nn.Module的apply方法，会递归地将_init_weights应用到所有子模块上，包括transformer和lm_head
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.02)
        

    def _init_weights(self, module):
        """ Initialize the weights 
            https://github.com/openai/gpt-2/blob/master/src/model.py#L50
            在原始的openai的TensorFlow实现中, 初始化使用的std等参数并不是常见的默认mean=0,std=1的高斯分布
            为了尽可能和原始实现一致, 这里也需要改一下初始化
            对于Layernorm层，默认pytorch就是w初始化为1，b初始化为0，所以不需要额外修改

            这里目前存在一个问题: wte和lm_head共享权重→ wte先以0.01初始化, lm_head先以0.02初始化,所以有同一个权重被初始化了两次 
            但是这并没什么问题, 所以暂时不用改
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module,'residual_scale_init'):
                std *= (2*self.config.n_layer)**(-0.5)   # 这里乘2是因为每个block其实有两个残差连接，注意力和MLP
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            # 对应conv1d的w是std 0.02， b直接全部初始化为0
            # https://github.com/openai/gpt-2/blob/master/src/model.py#L50
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.01)
            # 对应 https://github.com/openai/gpt-2/blob/master/src/model.py#L152
            # 但是原始的openai实现里， wte是std=0.02, wpe是std=0.01

    # @classmethod 将类中的普通方法转换为了“类方法”，它绑定的是“类本身”，而不是“类的实例”。
    # 下面方法的第一个参数 cls代表 class，不需要手动传入它，Python 解释器会自动将类本身作为第一个参数传入。
    # 它可以访问和修改类属性（类变量），但不能访问实例属性（因为它没有 self，不知道具体是哪个实例）
    # 既可以通过类名调用，也可以通过实例调用。但无论哪种，传入的 cls 始终是 类名
    # @classmethod 最核心的用途是实现工厂模式和提供多种实例化方式。
    # 作为“替代构造函数”（工厂方法）
    # 在 LLM 中，我们经常需要根据不同的来源（配置文件、预训练权重路径、URL 等）来初始化模型。
    # Python 的 __init__ 只能有一种签名，但 @classmethod 可以帮我们实现多个优雅的构造函数。
    @classmethod
    def from_pretrained(cls, model_type):
        """loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'} 
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # 老师给的代码里其实是 n_embd，我这里前面全都是n_embed，所以全文一致即可
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embed=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embed=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embed=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embed=1600), # 1558M params
        }[model_type]    
        config_args["block_size"] = 1024
        config_args["vocab_size"] = 50257

        config = GPT2Config(**config_args)
        model = GPT2(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith(".attn.bias")]
        # discard this mask / buffer, not a param
        # 注意，不是丢掉 .attn.c_attn.bias 或者 .attn.c_proj.bias，而是.attn.bias

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained("gpt2") 
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        # 把标准的hf加载的权重state_dict，按照key，逐个赋值给上面我们自己构建的模型类对应的key
        sd_keys_hf = sd_hf.keys()
        # print(sd_keys_hf)
        # 下面这两句有点多余，我下载到的权重和用的transformers版本没有这两个masked
        # sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        # sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)

        # 所有nn.Linear的都要把weight转置一下 详见： 10_复现 GPT-2.md/TensorFlow vs huggingface(pytorch)历史差异
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape # 转置后的shape相同，则复制权重
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape, f"key = {k}, sd_hf shape is {sd_hf[k].shape}, sd.shape is {sd[k].shape}"    
                # 如果不是位于transposed列表，则直接复制即可
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

    def forward(self,idx):
        # idx.shape is (B,T) batch_size, sequence length
        B, T = idx.size()  #  Tensor.shape   Alias for size  See also Tensor.size()   
        # idx.size() == idx.shape https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.shape.html
        # 输入的序列长度要小于限制的block_size(上下文)
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        
        # 这部分就和 code\zero_gpt\bigram.py BigramLanguageModel的forward很像了
        # 有可能会在gpu上跑，所以这里对于新创建的张量，要额外指定下设备
        pos = torch.arange(0,T,dtype=torch.long, device=idx.device) 
        pos_emb = self.transformer.wpe(pos)  # 得到(T, n_embed)    pos.shape(T)在wpe.shape(block_size, n_embed)中索引 →(T,n_embed)
        tok_emb = self.transformer.wte(idx)  # 得到(B, T, n_embed) idx.shape(B,T)在wte.shape(vocab_size,n_embed)中索引 →(B,T,n_embed)
        x = pos_emb + tok_emb # pos_emb会自动广播，在T前面插入一个维度，大小为B
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # logits.shape (B,T, vocab_size)  lm_head这个层，输入是n_embed，输出是vocab_size
        return logits

    def configure_optimizers(self, weight_decay, learning_rate, device):
        # start with all of the candidate parameters(that requires grad)
        # param_dict的结构是: {param_name: param}
        param_dict = {pn:p for pn, p in self.named_parameters()}
        param_dict = {pn:p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decays, all biases and layernorms don't
        # 这里的n也是name的意思
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_group = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # num decayed parameter tensors: 50, with 124,354,560 parameters
        # num non-decayed parameter tensors: 98, with 121,344 parameters")

        # create AdamW optimizer and use the fused version if it is available
        # 这里是进行防御性检查，确保当前的pytorch版本实现的AdamW支持 fused参数
        # https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html
        # 本质上也是一种CUDA内核融合的加速手段
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device
        print(f'using fused AdamW: {use_fused}')
        optimizer = torch.optim.AdamW(optim_group, lr=learning_rate, betas=(0.9,0.95), eps=1e-8)
        # 这里定义看不懂的话，可以去 10_复现 GPT-2.md ## x.8 optimizer.param_groups 看
        return optimizer

def detect_device():
    device = "cpu"
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps' # mps是 backend of Apple Silicon
    print(f"using device: {device}")
    return device  

def sample_test():
    """复现jupyter里 
    generator("Hello, I'm a language model,", max_length = 30, max_new_tokens=30, num_return_sequences = 5)
    这部分代码完成的内容
    """
    num_return_sequences = 5
    max_length = 30
    model = GPT2.from_pretrained("gpt2")
    # model = GPT2(GPT2Config) # 直接用只是随机初始化的模型生成的也不完全是一堆乱码，因为token本身对应的是规整的内容，所以但看某些字符串是ok的，但是整体就比较混乱
    model.eval() 
    # 这句话在这里可能发挥不了什么作用，因为目前这个model中没有dropout,BN等train和inference阶段表现不同的模块。问了AI，详见: 10_复现 GPT-2.md
    # 测试发现，这句注释掉或者不注释掉结果一样
    # 老师给的规整代码里后面添加了 dropout 层，就会不一样了
    device = detect_device()
    model.to(device)

    # 构建prefix token
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode("Hello, I'm a language model,")  # https://tiktokenizer.vercel.app/?model=gpt2  长度为8
    tokens = torch.tensor(tokens, dtype = torch.long) # 没在这里写 , device='cuda'
    tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1) 
    # (5, 8) 这里是为了方便演示，所以直接把同一个输入重复五次，这样就对应 transformers的pipeline的num_return_sequences参数了
    # unsqueeze Returns a new tensor with a dimension of size one inserted at the specified position.
    # unsqueeze(0) 在开头插入一个维度，作为batch维度
    # repeat Repeats this tensor along the specified dimensions. 重复第一维的数据num_return_sequences次
    x = tokens.to(device)  # x is (B,T) B=5, T=8
    # print(x)

    # 开始循环生成next token
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    # max_length 这里是prefix + 新生成的 一共的长度 
    # 接下来的循环里，会给每行数据，都在后面加上新的一列(其实只有一个数字，就是next token)
    # x.size(1) 等价于 x.size()[1]
    while x.size(1) < max_length:
        with torch.no_grad():
            logits = model(x)  # (B,T,vocab_size)   # 这里其实就对对于T中的每一个，比如T=5,也就是为 1~5这五个idx都生成了next token的vocab_size每个类的概率
            # take the logits at the last position
            assert not torch.isnan(logits).any(), "Logits contain NaN before softmax!"
            assert not torch.isinf(logits).any(), "Logits contain Inf before softmax!"
            logits = logits[:,-1,:] # (B, vocab_size)  所以只需要每个T的最后一个字符，因为只看这个的next  while循环下面有一段这个代码的解释
            # get the probabilities
            probs = F.softmax(logits, dim = -1)  # torch.softmax  Alias for torch.nn.functional.softmax()
            # do top-k sampling of 50 (huggingface pipeline default)
            # https://huggingface.co/docs/transformers/v5.21.0/en/main_classes/text_generation#transformers.GenerationConfig.top_k
            # top_k： The number of highest probability vocabulary tokens to keep for top-k-filtering. This value is set in a model’s generation_config.json file. If it isn’t set, the default value is 50.
            # 从 https://huggingface.co/docs/transformers/v5.21.0/en/main_classes/pipelines#transformers.TextGenerationPipeline 找到上面的链接
            #  [Text generation strategies]() and [Text generation]()
            # 大致的处理逻辑在： https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py  generation文件夹这里面的几个脚本中

            topk_probs, topk_indices = torch.topk(probs, 50, dim = -1) # 对概率那个维度取前50概率的结果 topk_probs.shape(B,50) (5,50)
            ix = torch.multinomial(topk_probs, 1) # 对概率最高的50个值，采样1次 (5,1)，作为batch中每个序列的next token, 这里取出来的是在50个概率里的indices
            xcol = torch.gather(topk_indices, -1, ix) # 需要把ix从50个概率里的索引，还原到probs里的索引 
            # topk_indices(5,50)  ix(5,1) → xcol(5,1)  
            # 假设topk_indices是 [80,33,99,500,....],50个索引，则ix比如是[2,3]
            # 则topk_indices[ix] = [99,500],没问题
            # 但是这里topk_indices是(5,50)这样的维度，写成topk_indices[:,ix]是对每行都取[2,3] 所以不行，要用gather函数 相当于是沿着某个dim进行slice
            x = torch.cat([x, xcol], dim = -1)  # x(B,T) xcol(B,1) 这里dim写1或者-1效果是一样的

    print(f"x.shape: {x.shape}")
    for i in range(num_return_sequences):
        tokens = x[i,:].tolist()
        decoded = enc.decode(tokens)
        print(">", decoded)
    # import numpy as np
    # a = np.array([[[1,2],[3,4],[5,6]],[[1,2],[3,4],[5,6]]])
    # a.shape  # (2, 3, 2)
    # a[:,-1,:]
    # array([[5, 6],
    #    [5, 6]])
    # a
    # array([[[1, 2],
    #         [3, 4],
    #         [5, 6]],

    #        [[1, 2],
    #         [3, 4],
    #         [5, 6]]])

def test_load_data():
    with open("code/zero_gpt/input.txt", 'r') as f:
        text = f.read()
    data = text[:1000]

    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    tokens = enc.encode(data)

    B, T = 4,32
    buf = torch.tensor(tokens[:B*T+1])
    x = buf[:-1].view(B,T)
    y = buf[1:].view(B,T) 
    # print(x.dtype, y.dtype)  # torch.int64 torch.int64
    return x,y


def train_test():
    # 1. 检测硬件
    device = detect_device()
    model = GPT2(GPT2Config()) # 直接用默认的gpt-2的配置来初始化一个模型
    model.to(device)

    x = None
    y = None
    # 2. 准备数据，一般会用一个小数据集进行测试
    x,y = test_load_data()
    
    # 3. 前向
    x = x.to(device)
    logits = model(x)
    # print(logits.shape) # torch.Size([4, 32, 50257])
    
    # 4. 损失  y.shape (4,32)
    y = y.to(device)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))   # 相当于是 (128, 50257) 和 (128,) 计算交叉熵
    print(loss)   
    # 不修改初始化： tensor(10.8736, device='cuda:0', grad_fn=<NllLossBackward0>)
    # 按照gpt2修改初始化后：tensor(10.9520, device='cuda:0', grad_fn=<NllLossBackward0>)
    # -ln(1/50257) = 10.82  也就是随机初始化的网络，输出的概率是均匀分布的，所以损失大约是10.82
    # 1️⃣ 这里是要确定随机的初始网络的损失在一个合理范围， 详见:  10_复现 GPT-2.md## 3.4 网络初始损失校准
    return

    # 验证 wte和lm_head是否也是梯度共享的
    # loss.backward()  # 反向传播，计算梯度
    # weight_data_ptr = model.transformer.wte.weight.data_ptr()
    # weight_grad_ptr = model.transformer.wte.weight.grad.data_ptr()
    # print("权重数据 (data) 的内存地址:", weight_data_ptr)
    # print("权重梯度 (grad) 的内存地址:", weight_grad_ptr)
    # print(f"\n两者的地址相同吗? {weight_data_ptr == weight_grad_ptr}")
    # # print(model.transformer.wte.weight.grad)  # 这里打印的是embedding层的梯度，其他层的梯度也可以打印出来
    # # print(model.lm_head.weight.grad)  # 这里打印的是lm_head层的梯度，其他层的梯度也可以打印出来
    # print(type(model.transformer.wte.weight)) # <class 'torch.nn.parameter.Parameter'>
    # print( (model.transformer.wte.weight.grad== model.lm_head.weight.grad).all() ) # True  因为wte和lm_head是共享权重的，所以梯度也是共享的
    # # tensor(True, device='cuda:0')
    # return 
    
    # 5. 循环： 前向 + 反向传播 + 优化
    optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4)
    for i in range(50):
        optimizer.zero_grad()
        logits = model(x)     # 注意，每次前向传播都要重新计算logits，因为上一次的logits已经被计算图释放了
        # 不写这句会报错：
        # RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). 
        # Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). 
        # Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward() 
        # 函数说明中包含以下文字：
        # This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it
        optimizer.step()
        print(f"step {i}, loss: {loss.item()}")
"""
# 可以看到，优化速度很快，AdamW是LLM最常用的优化器，优化速度比SGD快
# 2️⃣ 这里是要确定可以在小批次上过拟合~
step 0, loss: 11.058815956115723
step 1, loss: 6.693945407867432
step 2, loss: 4.428771495819092
step 3, loss: 2.6976735591888428
step 4, loss: 1.5454829931259155
step 5, loss: 0.8513641953468323
step 6, loss: 0.46097010374069214
step 7, loss: 0.26679426431655884
...
step 46, loss: 0.0029956488870084286
step 47, loss: 0.0029182264115661383
step 48, loss: 0.0028461928013712168
step 49, loss: 0.002778944093734026
"""
        
import numpy as np
def load_tokens(filename):
    npt = np.load(filename)
    npt = npt.astype(np.int32) # added after video
    # Earlier version of PyTorch may have difficulty converting from uint16 to long. 
    # add npt = npt.astype(np.int32) to use numpy to convert uint16 to int32 before converting to torch tensor and then converting to long.
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

import tiktoken
class DataloaderLite:
    # 根据官方的 PEP 8 代码风格指南，如果没有需要继承的基类，推荐直接省略括号，这样代码看起来更干净。
    # 修改数据加载器使其可以对不同的DDP中的进程使用不同的数据，
    # 这是目前老师可以找到的最简单的实现了，相当于一个轻量级的分布式数据加载器 simple distributed data loader light
    # 当process_rank = 0，num_processes=1时，其实和之前非DDP的是完全一致的效果
    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B    # batch size
        self.T = T    # sequence length
        self.process_rank = process_rank   # 区分不同进程用的rank秩(int)
        self.num_processes = num_processes # 总的进程数
        assert split in {'train', 'val'}

        # 以前的莎士比亚数据集
        # load tokens from disk and store them in memory 把数据从硬盘加载到内存里
        # with open("code/zero_gpt/input.txt", 'r') as f:
        #     text = f.read()
        # enc = tiktoken.get_encoding('gpt2')
        # tokens = enc.encode(text)
        # self.tokens = torch.tensor(tokens, dtype=torch.long)
        # print(f"loaded {self.tokens.size(0)} tokens from input.txt")
        # print(f"1 epoch = {len(self.tokens) // (self.B * self.T)}  batches")

        # 新的FineWeb-Edu数据集的数据加载部分
        data_root = "edu_fineweb10B"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards)>0, f"no shards found for split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        # 这里 master_process虽然提示黄色，但是执行并不会报错，因为python的作用域与延迟执行机制
        # 在 Python 中，函数或类方法的定义（def）只是将代码块编译并绑定到名称上，并不会立即执行方法体内的代码。
        # 变量的查找遵循 LEGB 规则（Local -> Enclosing -> Global -> Built-in）。
        # 代码的执行过程如下：
        # 类定义阶段：Python 解析 class DataloaderLite 及其内部的方法时，只是记录了方法的结构，并不会去检查 master_process 是否存在。
        # 全局变量初始化阶段：代码继续向下执行，通过判断 ddp 环境变量，在`全局作用域`中明确赋值了 master_process = ddp_rank == 0 或 master_process = True。
        # 方法调用阶段：直到脚本底部执行到 train_loader = DataloaderLite(B=B, T=T, process_rank = ddp_rank, num_processes = ddp_world_size, split='train') 时，才会真正进入该方法内部。
        # 此时，Python 在局部作用域找不到 master_process，会向上查找到全局作用域，而该变量此时已经定义完毕，因此可以正常获取，不会抛出 NameError。

        # state
        # 为了让不同进程之间位置错开，所以这里的初始位置状态就不是0了，而是
        # 假设B=16，T=1024，则对于rank0,就是从0开始，对于rank1，就是从16*1024开始，...
        # self.current_position = self.B * self.T * self.process_rank
        self.reset() # 专门创建一个reset函数，除了初始化的时候使用外，在训练的训练过程中，每次都要重置val_loader

    def reset(self):
        # state
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank
    
    def next_batch(self):
        B, T, num_processes = self.B, self.T, self.num_processes
        buf = self.tokens[self.current_position:self.current_position + B*T + 1]
        x = buf[:-1].view(B,T)
        y = buf[1:].view(B,T)
        self.current_position += B * T * num_processes  # 推进的时候，要跳过所有的进程数的数据
        # if loading next batch data would out of the bounds, reset for next epoch
        # if self.current_position + B*T + 1 >= self.tokens.size(0):   # 以前单个GPU的数据重置标准
        # if self.current_position + B*T*num_processes + 1 >= self.tokens.size(0):  # 现在8个gpu的数据重置标准
        if self.current_position + B*T*num_processes + 1 >= len(self.tokens): # 改为fineweb_edu数据集的 当单个shards中的词元消耗完后
            self.current_shard = (self.current_shard + 1)%len(self.shards) # 切换到下一个切片，必要时循环回起始切片( (99+1)%100 = 0)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = self.B * self.T * self.process_rank
        # 单gpu和8gpu ddp的数据重置标准不同，导致每个梯度累积(32step vs 4step)的loss不同，要验证这种差异是否在可接受的范围内
        # 有个简单的方案：大幅减小总批次的大小，即：make the total batch_size smaller，
       
        # grad_accum_steps = total_batch_size//(B * T * ddp_world_size)   
        # 之前是 16(batch_size)*1024(sequence length)*8(gpu nums) =  2**4 * 2**10 * 2**3 = 2**17
        # 之前设置的total = 524288 = 2**19  则 2**19/2**17 = 4 所以之前ddp的8个gpu中每个gpu的梯度累积是4step
        # 将B从16改为4，则 4*1024*8=32768=2**15 则 2**19/2**15 = 2**4 = 16，即每个gpu要执行16次梯度累积
        # 通过减小数据边界的影响来改善loss的差异，就会发现loss很接近了 详见 10_复现 GPT-2.md ### DDP的极简DataLoader带来的数据边界不对齐问题
        return x,y

def get_lr(it, max_lr, min_lr, warmup_steps, max_steps):
    if it<warmup_steps:
        return max_lr/warmup_steps*(it+1)   
    if it>max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps)/(max_steps - warmup_steps) 
    assert 0 <= decay_ratio <= 1  
    coeff = 0.5*(1.0 + math.cos(math.pi*decay_ratio))
    return min_lr + coeff*(max_lr - min_lr)

# python code/gpt2/train_gpt2.py
# CUDA_VISIBLE_DEVICES=6 python train.py
# DDP launch:
# torchrun --standalone --nproc_per_node=8 code/gpt2/train_gpt2.py
def train():
    # DDP执行（分布式数据并行）
    # 可以参考： https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html#combining-ddp-with-model-parallelism
    # run the training loop
    from torch.distributed import init_process_group, destroy_process_group
    # set up DDP(distributed data parallel)
    # torchrun command sets the env variable RANK, LOCAL_RANK, and WORLD_SIZE
    ddp = int(os.environ.get('RANK', -1))!=-1 # is this a ddp run? 
    # 如果DDP在运行，则肯定会设置上面几个环境变量，所以以此作为检测DDP是否运行的标准，虽然有点粗糙，但是可以达到目的
    if ddp:
        # use of DDP atm demands CUDA, we set the device appropriately accordingly to rank
        assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
        init_process_group(backend='nccl')
        ddp_rank = int(os.environ['RANK']) 
        # 每个进程都会有一个RANK标记，根据RANK区分不同的进程(例如:运行在gpu0上的rank=0，gpu1上的rank=1)，除此之外，进程运行的是同样的脚本
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        # LOCAL_RANK仅在multi-node环境中使用，指的是单个节点上的GPU编号；如果是单机8卡，即单个节点8个GPU
        ddp_world_size = int(os.environ['WORLD_SIZE']) # world_size = n_gpus 表示正在运行的进程总数 一般等于GPU数量
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0 # this process will  do logging, chekpointing etc.
        # 主进程一般是 rank=0的进程
        # ddp_rank = 0
        # master_process = ddp_rank==0
        # master_process # True

    else:
        # vanilla, no-DDP run
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = detect_device()
        # 这里是非DDP的情况，所以只会有单个进程，不需要考虑多进程会导致打印print多次

    # added after video, pytorch can be serious about it's device vs. device_type distinction
    # torch.autocast(device_type: str) 第一个参数接受的不是准确的 device,而必须是 device_type,比如: cuda,cpu
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1337)

    enc = tiktoken.get_encoding("gpt2")

    # train_loader = DataloaderLite(B=4, T=32) # 跑初始化测试用
    # GPT3中最小的模型的batch_size是 0.5m, 即50w tokens, 0.5e6/1024 = 488.28 所以需要把B改成488左右
    # 尝试使用梯度累积技术 Gradient Accumulation
    total_batch_size = 524288   # 2**18=262144  2**19=524288 所以选择这个，而不是无法被2多次整除的 50 0000
    B = 64     # 如果开启了DDP，则每个进程的数据也都是 B,T这样的train_loader,但是梯度累积上有变化，需要把进程数考虑进去
    T = 1024   
    # 如果要完全遵循gpt3的参数,这里序列长度/上下文窗口要改成2048
    # 同时,为了保证每一步的处理的tokens数一致 依然是50w左右,B也需要对应修改为32
    assert total_batch_size % (B * T * ddp_world_size)==0,"make sure total_batch_size is divisible by B * T * ddp_world_size"
    grad_accum_steps = total_batch_size//(B * T * ddp_world_size)   
    # 按照这种批次要累计的步数 2**19/(16*1024) = 2**19/(2**4 * 2**10) = 2**5 = 32  当前优化的结果是90ms一个，则32个需要大约3分钟左右
    # 如果用8卡的配置 配上DDP 则梯度累积就从32变成了4


    # 这里为了防止DDP打印8次，需要限制只有主进程才可以打印
    if master_process:
        print(f"total desired batch size is {total_batch_size}")
        print(f"=> caculated gradient accumulation steps: {grad_accum_steps}")
    
    # 测试一下进程启动 打印情况（注意: gpu序号不一定是按照顺序的，0号也不一定是第一个打印出来的）
    # print("there is gpu: ", ddp_rank, 'Bye')
    # import sys;sys.exit()

    # 调整数据加载器使其可以识别对应的ddp_rank和进程总数 ddp_world_size
    train_loader = DataloaderLite(B=B, T=T, process_rank = ddp_rank, num_processes = ddp_world_size, split='train')  # 实际运行对应的参数
    val_loader = DataloaderLite(B=B, T=T, process_rank = ddp_rank, num_processes = ddp_world_size, split='val') 
    torch.set_float32_matmul_precision("high") # 开始TF32的matmul精度模式，只有A100/`Ampere`之后的架构才可以开启这个特性

    # 由于上面设置了随机数，所以8个进程创建的模型是完全一模一样的
    model = GPT2(GPT2Config(vocab_size= 50304)) # 直接用默认的gpt-2的配置来初始化一个模型，修改其中的odd的超参，加快计算速度，改为偶数even
    model.to(device)  
    use_compile = False # 由于编译过的模型在推理和HellaSwag评测的时候会报错，因此，这里默认不进行编译
    if use_compile:
        model = torch.compile(model)  # torch.compile是pytorch2.0的新特性，主要是为了加速模型的训练和推理，类似于tensorflow的XLA编译器
    # import code; code.interact(local=locals())
    # 需要将模型封装到ddp中,但是前向传播过程中，模型不需要有任何改动，DDP的实现也是和常规的前向是一致的，但是反向则不同
    # 每个独立的gpu都会有自己这部分数据产生的所有参数的梯度，
    # 在反向传播结束后，调用allReduce操作进行全局归约，这一操作的本质是对所有节点的梯度进行平均处理，然后把计算得到的平均值同步到所有节点去
    from torch.nn.parallel import DistributedDataParallel as DDP
    if ddp:
        model = DDP(model, device_ids = [ddp_local_rank]) # 这里的device_ids放的一定是local_rank
    raw_model = model.module if ddp else model

    max_lr = 6e-4       # 由于下面会用schedule来调整lr，因此优化器里设置的lr其实并不发挥作用
    # 这里的max_lr设置的很保守,可以直接放大三倍,这样训练的更快~,可以多试试,预训练的超参有很大的优化空间
    min_lr = max_lr*0.1
    warmup_steps = 715   # gpt3论文 前375m的token预热， 375*10**6 / 2**19 = 715 所以预热步数就是 715  直接这样写也可以：375e6/2**19
    # 但是这里的预热步数写的有点温和了，其实100步都完全够了
    max_steps = 19073    
    # 注意，这里没有epoch的概念。。。 19073刚好是训练完10B数据的步数
    # 可以19073*4训练4个epoch,刚好8小时一晚上,看看效果会不会有所提高
    # total_batch_size = 524288 每个训练步处理 2**19 = 524288个token 
    # 总量是10B(100亿 = 10**2 * 10**8 = 10**10)，则 10**10/2**19 = 19073.4 所以一个epoch需要19073个step
    # optimizer = torch.optim.AdamW(model.parameters(), lr = 3e-4, betas=(0.9, 0.95), eps=1e-8)
    optimizer = raw_model.configure_optimizers(weight_decay = 0.1, learning_rate = 6e-4, device = device)

    # 创建一个日志目录，来写checkpoints以及记录日志到log.txt文件中，包括训练损失，验证损失以及hellaswag准确率
    log_dir = "log"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"log.txt")
    with open(log_file, "w") as f:
        pass

    # 对于DDP的反向传播，由于这里启动了梯度累积，希望能逐步累加，而不是每次计算后都进行同步操作
    # 即：希望 micro_step 到达 grad_accum_steps-1 的时候，再去平均所有的梯度
    # 即: 所有进程自己的梯度累积操作执行完了之后，再进行进程之间的梯度allReduce操作
    # https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync
    # 需要使用 no_sync() 这个方法， 文档示例写的很一般，去源码中可以看到：其实就是换了一个梯度对象
    # https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/parallel/distributed.py#L1680
    for step in range(max_steps):
        t0 = time.time()
        last_step = (step == max_steps - 1) # 判断是否到达了训练的最后一步
           
        # 注意，一般算val_loss是为了和train_loss对比判断有没有过拟合，但是由于数据很多，基本不会重复，所以通常预期val_loss和train_loss会基本保持一致
        # 也可以尝试直接用 OpenAI发布的gpt2的权重初始化，来看一下这个模型的泛化能力如何
        # 如果增加epoch，而不是现在的1个epoch的话，则数据就开始重复，就可能就会过拟合了，即val_loss和train_loss就不会一致了

        # 每100steps评估一次，第0个steps也会评估
        if step % 250 == 0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                val_loss_steps = 20
                for _ in range(val_loss_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y = y.to(device)
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits = model(x)  
                        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                        val_loss_accum+=loss.detach()
                    val_loss_accum/=val_loss_steps
                    # loss = loss/val_loss_steps
                    # val_loss_accum+=loss.detach()
                    # 这部分看着有点违和，应该是在从train的带有梯度累积的那块赋值过来懒得改了
                    # loss = loss/grad_accum_steps  
                    # loss_accum+=loss.detach()
                    # 实际上这里目的还是为了求平均， 
                    # 即: val_loss = (step1_loss/20)+  (step2_loss/20) + .. +  (step19_loss/20) = (step1_loss + step2_loss + .. + step19_loss)/20
                    # 这里懒得改的结果就是会多执行19次除法操作
                    # 无效的“浮点数精度防御”：在累加极多次（比如几万次）时，为了防止“大数吃小数”（Float32 精度有限，累加到后期微小的增量会被忽略），有人会采用“先缩小再累加”的策略。
                    # 但 这里只有 20 次循环，Float32 的精度（约 7 位有效数字）完全足够容纳 20 个 loss 值的累加，根本不存在精度丢失的问题。
            if ddp:
                dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
            if master_process:
                print(f"validation loss: {val_loss_accum.item():.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} val {val_loss_accum.item():.4f}\n")
                # 保存检查点
                # 这里只是为了避免重复写一次  if master_process:,其实放在评估的循环外面完全ok
                if step > 0 and (step % 5000 == 0 or last_step):
                    # optionally write model checkpoints
                    checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
                    checkpoint = {
                        'model': raw_model.state_dict(),
                        'config': raw_model.config,
                        'step': step,
                        'val_loss': val_loss_accum.item()
                    }
                    # you might also want to add optimizer.state_dict() and
                    # rng seeds etc., if you wanted to more exactly resume training
                    torch.save(checkpoint, checkpoint_path)
        
        # 用hellaswag评估，由于每个样本的长度不同，因此评估期间也有动态tensor shape的问题，所以不可以用compile模型
        # 把 hellaswag.py里的关键内容复制过来
        if (step % 250 == 0 or last_step) and not use_compile:
            num_correct_norm = 0
            num_total = 0
            dataset = load_dataset("Rowan/hellaswag", split="validation", cache_dir = DATA_CACHE_DIR)
            for i, example in enumerate(dataset):
                # 由于有ddp的问题，所以每个ddp进程只推理一部分样本， 
                # 比如: 
                # ddp_rank 0 就只看 0, 8,16
                # ddp_rank 1 就只看 1, 9,17 ...
                if i % ddp_world_size !=ddp_rank:
                    continue

                _, tokens, mask, label = render_example(example)
                tokens = tokens.to(device)  # ddp的情况里，判断过 device = f"cuda:{ddp_local_rank}"
                mask = mask.to(device)
                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits = model(x)  
                    pred_norm = get_most_likely_row(tokens, mask, logits)
                num_total+=1
                num_correct_norm += int(pred_norm == label)
            # reduce the stats across all processes
            if ddp:
                num_total = torch.tensor(num_total, dtype=torch.long, device=device)
                num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
                dist.all_reduce(num_total, op = dist.ReduceOp.SUM)
                dist.all_reduce(num_correct_norm, op = dist.ReduceOp.SUM)
                num_total = num_total.item()
                num_correct_norm = num_correct_norm.item()
            acc_norm = num_correct_norm / num_total
            if master_process:
                print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} hella {acc_norm:.4f}\n")                
                        


        # 除了评估val_loss之外，也会评估一下推理情况
        # once in a while generate from the model (except step 0, which is noise)
        # disabled because torch.compile throws a scary error i can't solve rn
        # if you disable torch.compile, this code works fine
        # 这部分其实就是从 code\gpt2\10_gpt.ipynb ##对照py脚本 这部分直接复制的
        # 由于如果model是torch.compile过的会报错，因此，这里这部分采样推理的代码先暂时不执行
        # 报错的原因在于：torch.compile 默认对 Tensor 的 Shape 是静态假设的，while 循环引入了动态 Shape（Dynamic Shape） 
        # xgen的shape一直在改变 xgen = torch.cat((xgen, xcol), dim = 1) Dynamo 记录 Guard：xgen.shape == (B, 5) 随着操作执行 Dynamo 检查 Guard，发现 Shape 不匹配，Guard 失效。
        # 导致Dynamo 被迫在后台重新 Trace 并重新编译（Recompile）一个新的计算图。随着 while 循环执行，xgen 的长度从 5 增加到 32，每次循环都会触发一次重编译。
        # PyTorch 为了防止这种无限重编译导致程序卡死，设置了默认的重编译次数上限（通常是 8 次）。当 xgen 的长度变化超过这个阈值时，TorchDynamo 会直接抛出异常
        # torch._dynamo.exc.InternalError: recompilation limit exceeded 或者 torch._dynamo.exc.Unsupported: data-dependent guard / dynamic shape not supported
        if (step % 250 == 0 or last_step) and not use_compile:
            model.eval() 
            num_return_sequences = 4
            max_length = 32
            tokens = enc.encode("Hello, I'm a language model,")
            tokens = torch.tensor(tokens, dtype=torch.long)
            tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
            # Returns a new tensor with a dimension of size one inserted at the specified position. 插入一个轴，作为batch
            xgen = tokens.to(device)
            sample_rng = torch.Generator(device=device) 
            # rng是 Random Number Generator的简写
            # 注意，以前看到Generator是在 code\4_MLP2_makemore.ipynb 是用在 变量初始化来假装是线性层权重
            # g = torch.Generator().manual_seed(2147483647) 
            # C  = torch.randn((vocab_size, n_embd), generator=g)
            # 添加这个 sample_rng就可以直接控制随机数的采样过程，同时不会影响训练时使用的那个默认的全局生成器
            sample_rng.manual_seed(42+ddp_rank)  
            # ddp环境下，每个ddp进程都要执行这段命令，所以设置每个卡/模型随机数不一样，这样生成的结果也不一样
            while xgen.size(1)<max_length:
                with torch.no_grad():
                    logits = model(xgen)    # (B,T,vocab_size)
                    logits = logits[:,-1,:] # (B, 最后一个token的预测结果，vocab_size)
                    probs = F.softmax(logits)
                    topk_probs, topk_indices = torch.topk(probs, k = 50, dim = -1)
                    ix = torch.multinomial(topk_probs, 1, generator= sample_rng) # (B,1)
                    xcol = torch.gather(topk_indices, dim = -1, index = ix)
                    xgen = torch.cat((xgen, xcol), dim = 1) # (B,T,vocab_size)
            for i in range(num_return_sequences):
                tokens = xgen[i, :max_length].tolist()
                decoded = enc.decode(tokens)
                print(f"rank {ddp_rank} sample {i}: {decoded}")

        # 训练部分
        model.train()  # 从model.eval()改为train()状态
        optimizer.zero_grad()
        loss_accum = 0.0
        # 改为Gradient Accumulation来用有限的显存模拟大批量batch训练
        for micro_step in range(grad_accum_steps):
            x,y = train_loader.next_batch()  # 这里没有在DataloaderLite的init里把所有文本都放到gpu里，而是后面调用的时候一批一批的放，主要是为了节约gpu
            x, y = x.to(device), y = y.to(device)
            if ddp:
                model.require_backward_grad_sync = (micro_step == grad_accum_steps-1)
                # 即：只在梯度累积的最后一步把require_backward_grad_sync变为True(执行梯度同步)，其余都是False(不执行梯度同步) 
                # 视频后备注: 但是这个变量实际上在前向和反向的时候都用了,所以要提前    
                # 以前这部分在 loss_accum+=loss.detach()和 loss.backward() 之间
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits = model(x)  
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss = loss/grad_accum_steps   # 这步也会算在loss的梯度里面
            loss_accum+=loss.detach()
            loss.backward() 
        import torch.distributed as dist
        if ddp:
            loss_accum = dist.all_reduce(loss_accum, op = dist.ReduceOp.AVG)
        # 根据gpt3论文 clip the global norm of the gradient at 1.0 梯度裁剪控制到1.0
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step, max_lr, min_lr, warmup_steps, max_steps)
        optimizer.param_groups[0]['lr'] = lr  # 直接修改optimizer的学习率
        # 只有1个param_groups 不用遍历，直接改就行了
        # for param_group in optimizer.param_groups:
        #     import code; code.interact(local=locals())
        #     param_group['lr'] = lr
        optimizer.step()
        torch.cuda.synchronize()  # 等待所有GPU操作完成，确保计时准确
        t1 = time.time()
        dt = (t1 -t0)*1000  # miliseconds(毫秒)
        tokens_processed = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size
        tokens_per_sec = tokens_processed / (t1 - t0) # 每秒处理的token数量 tokens per second throughout
        if master_process:
            print(f"step {step:4d} | loss: {loss_accum.item():.6f} |  lr: {lr:.4f} |norm: {norm:.4f} | dt: {dt:.2f}ms | tokens/sec: {tokens_per_sec:.2f}")
            with open(log_file, "a") as f:
                f.write(f"{step} train {loss_accum.item():.6f}\n")

    # 训练结束之后，要释放掉资源，不然会warning
    if ddp:
        destroy_process_group()
    """
        这次由于不是对单个batch进行优化，所以不会出现在单个batch上过拟合的情况
        同时，由于有50257个token，但是这些token大部分都不在莎士比亚文本中，
        所以一个很简单的优化方向就是：把那些没出现过的tokens的logits直接置为负无穷，这样就不会去优化这些token的权重了
    """

# python code/gpt2/train_gpt2.py
# torchrun --standalone --nproc_per_node=8 code/gpt2/train_gpt2.py
if __name__ == "__main__":
    # 1. 测试模型结构是否正确，是否可以正确加载gpt-2权重
    # model = GPT2.from_pretrained("gpt2")
    # print("didn't crash yay!")

    # 2. 验证模型前向传播是否正确，确认了hf的采样生成过程有额外设置
    # sample_test()
    """
    # model = GPT2.from_pretrained("gpt2")的输出结果
    > Hello, I'm a language model, not a program.

    So this morning I started studying for the interview in the lab. This was not
    > Hello, I'm a language model, and one of the main things that bothers me when they create languages is how easy it becomes to create something that
    > Hello, I'm a language model, and I wrote it off on the grounds that a language model would make me more fluent. But I'm not
    > Hello, I'm a language model, I really like languages. I like languages because like, they're good. And the way we talk about languages
    > Hello, I'm a language model, a language model I'm using for data modelling. All I did was test the results and then I wrote some

    # model = GPT2(GPT2Config) 的输出结果
    > Hello, I'm a language model, LynnYo radiant toddler baptized� disguised Hindi consolidate relig dispatcherspeak*:......... courageous gaming motherboardgodUltvousTax pixel
    > Hello, I'm a language model, online patrol centrist hose 2004 Garage wont Iz Glow recounted signal crus cared WRITE Barnonna disparopens Canal outsourcing EDITIONalling
    > Hello, I'm a language model,sovjewbook Schalatated Saintscolor Gohan� interpreicumSynopsisommel colonel se� 🙂 foundations insertion patternsras
    > Hello, I'm a language model,oterichaoosity imagery baptized Richardson Lar214 sham notes Partnership Propinqu Vaticanismo swipeha sighording Eatonmeric motions
    > Hello, I'm a language model, arguablywitz tags590 wombexistent tourist Beginning Byron Dahl Stellaificationanticipated249 schemesborn Nebula ForestsouthHER Traffic perimeter
    """
# 对照jupyter中用hf加载的权重，使用上面的方式生成，结果是相同的，说明模型结构是完全没问题的！所以hf里写了那么大一串代码，其实很多都是多余的。。
# 但是和原始的hf的pipeline结果不同，说明hf在采样生成的时候还有些别的操作

    # 3. 不从gpt2的预训练权重加载，从随机(构建网络的时候其实就默认初始化了)开始训练一个自己的gpt2权重，要比原始的强~
    # train_test()
    # test_load_data()
    # 4. 真正的训练，使用完整的莎士比亚文本的批次数据
    # start = time.time()
    train()
    # 3GB/8GB
    # print("耗时： ", time.time() - start)
    # 以50个batch为例，
    # 有权重共享的训练时间是: 8.954375267028809
    # 没有权重共享的训练时间是: 8.6 差不多，前向+


# 服务器上的运行记录  140GB H20-3e
# CUDA_VISIBLE_DEVICES=6 python train.py
# using device: cuda
# total desired batch size is 524288
# => caculated gradient accumulation steps: 32
# loaded 338025 tokens from input.txt
# 1 epoch = 20  batches
# num decayed parameter tensors: 50, with 124,354,560 parameters
# num non-decayed parameter tensors: 98, with 121,344 parameters
# using fused AdamW: True
# step    0 | loss: 10.929460 |  lr: 0.0001 |norm: 26.8521 | dt: 4928.92ms | tokens/sec: 106369.70
# step    1 | loss: 9.591244 |  lr: 0.0001 |norm: 8.2556 | dt: 4400.76ms | tokens/sec: 119135.90
# step    2 | loss: 9.152845 |  lr: 0.0002 |norm: 3.9851 | dt: 4401.89ms | tokens/sec: 119105.10
# step    3 | loss: 9.690960 |  lr: 0.0002 |norm: 9.4761 | dt: 4402.14ms | tokens/sec: 119098.52
# step    4 | loss: 8.954072 |  lr: 0.0003 |norm: 4.2440 | dt: 4401.45ms | tokens/sec: 119117.06
# step    5 | loss: 8.561056 |  lr: 0.0004 |norm: 2.2662 | dt: 4401.74ms | tokens/sec: 119109.14
# step    6 | loss: 8.264785 |  lr: 0.0004 |norm: 2.7377 | dt: 4402.01ms | tokens/sec: 119101.91
# step    7 | loss: 7.912852 |  lr: 0.0005 |norm: 2.3136 | dt: 4401.34ms | tokens/sec: 119119.98
# step    8 | loss: 7.526552 |  lr: 0.0005 |norm: 1.8833 | dt: 4402.11ms | tokens/sec: 119099.35
# step    9 | loss: 7.471400 |  lr: 0.0006 |norm: 8.1894 | dt: 4400.94ms | tokens/sec: 119130.83
# ...
# step   47 | loss: 5.696489 |  lr: 0.0001 |norm: 0.2292 | dt: 4367.86ms | tokens/sec: 120033.23
# step   48 | loss: 5.667216 |  lr: 0.0001 |norm: 0.1987 | dt: 4370.21ms | tokens/sec: 119968.61
# step   49 | loss: 5.665666 |  lr: 0.0001 |norm: 0.2148 | dt: 4367.85ms | tokens/sec: 120033.44
# A100 BFLOAT16 Tensor Core: 312 TFLOPS 
# https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
# H20-3e BF16  148TFLOPS	 (百度百科 H20 H20，是英伟达为遵守美国出口限制而推出，专为中国市场设计的AI加速器 是个阉割版的GPU)
# https://flopper.io/gpu/nvidia-h20-141gb
# 所以A100的BF16计算速度差不读是H20-3e的2倍，所以老师的结果比这个差不多也是2倍


# 老师实际对 10B的数据运行 19073 steps，需要的时间是 19073 * 0.33s(330ms) /60/60 = 1.74 h 1h40min左右，所以其实8 A100卡，10B的数据只需要2h就可以，感觉还可以接受 