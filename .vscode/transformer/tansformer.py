import torch #导入PyTorch库
import torch.nn as nn #导入神经网络模块用nn简写
import math
#自注意力
class SelfAttention(nn.Module): #  定义一个类，继承nn.module
    def __init__(self,dropout=0.1): #初始化函数，只要创建这个模块，就自动执行这里面的代码
        super().__init__()  #因为继承了nn.Module,所以用来调用父类的初始化函数
        self.dropout = nn.Dropout(dropout) #自己保存一个dropout层，以后就可以在携带self参数的函数中用，dorpout值后面可以传入
        self.softmax = nn.Softmax(dim=-1)#将得分转换成概率分布 在最后一个维度进行
    def forward(self,Q,K,V,mask=None): #当调用这个类，就会自动调用SelfAttention.forward(Q,K,V)
        #X:batch,seq_len,d_model
        #batch:一次送到模型的句子个数；seq_len：一个句子中 的token向量；d_model：embedding向量维度
        #Q，query向量 维度：batch，heads，seq_len_q,d_k
        #K，key向量 维度：batch，heads，seq_len_k,d_k
        #V，value向量 维度：batch，heads，seq_len_V,d_V
        # mask  的目的是为了告诉模型哪些位置需要忽略
        d_k = Q.size(-1) #q的最后一维是对每个query向量的维度，代表我们对每个query进行缩放
        #batch,heads,seq_len_q,d_k  *  batch,heads,d_k,seq_len_k(转置了) ->   batch,heads,seq_len_q,seq_len_k
        scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(d_k) #缩放使梯度稳定
        #如果提供了mask，则通过mask==0来找到需要屏蔽的位置，masked_fill将这些为宗旨的值改为-inf
        #然后经过softmax之后这些值会变为0
        #设置mask==0表示被屏蔽，mask==1则代表当前位置可见
        if mask is not None:
            scores = scores.masked_fill(mask==0,float('-inf'))
            #batch,head,seq_len_q,seq_len_k 对最后一维进行softmax，即对key进行，得到注意力权重矩阵，对每个query的key权
        attn = self.softmax(scores)
        attn = self.dropout(attn)#对注意力权重进行dropout，防止过拟合
        #attn:batch,heads,seq_len_q,seq_len_k V:batch,heads,seq_len_v,d_v ->attn*V:batch,heads,seq_len_q,d_v
        out = torch.matmul(attn,V) #加权V
        return out,attn
    
#多头注意力
class MultiHeadAttention(nn.Module): 
    def __init__(self,d_model,n_heads,dropout=0.1):
        super().__init__()
        #d_model是embedding向量维度512，n_heads是多头注意力的头数8
        #d_model必须能被n_heads整除，才能保证每个头的维度相同,结果64
        assert d_model %  n_heads == 0
        self.d_k =d_model // n_heads #每个头的维度 qkv的最后一维 = d_k
        self.n_heads = n_heads

        #将输入映射到Q,K,V三个向量，通过线性映射让模型具有学习能力
        self.W_q = nn.Linear(d_model,d_model)#query的线性映射，维度不需要改变，方便后续的多头拆分 (输入维度为512 输出维度也为512) 目的 让模型自己学习，什么样的特征适合当Query
        self.W_k = nn.Linear(d_model,d_model)#
        self.W_v = nn.Linear(d_model,d_model)#
        
        self.fc = nn.Linear(d_model,d_model)# 多头拼接后再映射回原来的d_model，让模型融合不同头的信息

        self.attention = SelfAttention(dropout) #使用我们定义好的selfattn，先实例化一个对象，方便后续调用
        self.dropout = nn.Dropout(dropout)   #防止过拟合
        self.norm = nn.LayerNorm(d_model)#用于残差后的归一化 归一化时针对这 512 维做处理
    def forward(self,q,k,v,mask=None):
        batch_size=q.size(0)#获取batch大小
        #[2,10,512] -> [2,10,8,64] -> [2,8,10,64]
        #（一次输入两个句子，每个句子10个token，每个token的维度为512） -1自动推断这一维度
        #q 的维度 batch,seq_len,d_model -> barch,seq_len,self.n_heads,self.d_k -> batch,self.n_heads,seq_len,self.d_k
        #为了让每个注意力头独立处理整个序列，方便后续计算注意力权重
        Q=self.W_q(q).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        K=self.W_k(k).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        V=self.W_v(v).view(batch_size,-1,self.n_heads,self.d_k).transpose(1,2)
        
        #计算注意力
        out,attn=self.attention(Q,K,V,mask)#attn为注意力权重[2,8,10,10]，out为注意力加权后的值[2,8,10,64]
        #batch，head,seq_len_q,d_v ->batch,seq_len_q,heads,d_v -> batch,seq-len_q,d_model)
        #contiguous目的是让tensor在内存中连续储存，避免view的时候报错
        #多头拼接
        out = out.transpose(1,2).contiguous().view(batch_size,-1,self.n_heads*self.d_k)# out:batch,seq_len,d_model
        out=self.fc(out)#让输入与输出一致，方便残差连接,拼接回去后 再过一个线性层
        out=self.dropout(out)#在训练阶段随机丢弃一些神经元，防止过拟合
        #残差连接+layernorm
        return self.norm(out+q),attn#返回输出和注意力权重


class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout=0.1):
        super().__init__()
        self.fc1=nn.Linear(d_model,d_ff)#输入维度d_model，输出维度d_ff 512 -> 2048，让模型学到更丰富的特征
        self.fc2=nn.Linear(d_ff,d_model)#保证第二个线性层输出维度等于第一个线性层的输入维度，为了后续做残差连接
        self.dropout=nn.Dropout(dropout)
        self.norm=nn.LayerNorm(d_model)#归一化，对最后一维进行归一化
    
    def forward(self,x):
        out=self.fc2(self.dropout(torch.relu(self.fc1(x)))) #先经过第一个线性层，再经过relu，再经过dropout，
        return self.norm(out+x) #残差的目的是为了保留输入的低阶信息，避免训练的时候信息丢失
    #先经过残差连接，再经过层归一化（为了稳定训练，加快收敛）

class EncoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout=0.1):
        super().__init__()
        #多头注意力机制 输入为src实现内部信息的交互，每个token都可以看到序列中其他token，从而可以学习到上下文依赖
        self.self_attn = MultiHeadAttention(d_model,n_heads,dropout)
        #对每个位置向量独立进行线性变换，可以提升模型表达能力
        self.ffn = FeedForward(d_model,d_ff,dropout)

    def forward(self,src,src_mask=None):
        #src输入序列张量 形状 batch,seq_len,d_model
        #src_mask 屏蔽padding位置，避免模型关注无效token（encoder）在decoder中mask用来防止看到未来的词
        # Q K V = src 对输入序列本身进行自注意力计算
        out,_=self.self_attn(src,src,src,src_mask)
        #经过前馈神经网络，每个位置token都会单独通过两层线性映射和激活函数，提升模型的表达能力
        out = self.ffn(out)
        return out
    
class DecoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout=0.1):
        super().__init__()
        #mask多头注意力机制
        #输入 tgt（目标序列）在翻译任务中 已经生成的前几个单词
        #计算目标序列内部的自注意力，通过mask遮挡住未来的token
        self.self_attn = MultiHeadAttention(d_model,n_heads,dropout)
        #交叉注意力，和encoder做交互
        #输入 Q= 当前解码器的输出 ，k=V= 来自编码器的memory(原序列上下文信息)
        #为了讲目标序列与原序列进行对齐
        self.cross_attn = MultiHeadAttention(d_model,n_heads,dropout)
        self.ffn = FeedForward(d_model,d_ff,dropout)#为了提升模型表达能力
    def forward(self,tgt,memory,tgt_mask=None,memory_mask=None):
        #tgt 目标序列 memory：编码器输出（原序列的表示）
        #tgt_mask: 屏蔽未来的token，memory_mask = PAD掩码
        
        #目标序列内部的自注意力，未来位置被mask
        out,_=self.self_attn(tgt,tgt,tgt,tgt_mask)
        #将目标序列和原序列进行交互，Q解码器当前的输出out，k=v=memory（编码器的输出）
        out,_=self.cross_attn(out,memory,memory,memory_mask)
        out = self.ffn(out)
        return out



#加入位置信息
class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=5000):
        super().__init__()
        #d_model是embedding向量维度，max_len是最大序列长度
        #初始化位置编码矩阵，形状为(max_len,d_model)
        pe = torch.zeros(max_len,d_model)
        
        
        #定义记录每个token位置的索引，0-max_len-1
        #[max_len,1] 方便与后续缩放因子
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        #div_term 每个唯独得到缩放因子， torch.arange(0.d_model,2):生成偶数维度索引 0 2 4 对应公式就是2i
        #torch.arrange(0,d_model,2).float*(-math.log(10000.0)/d_model) = (2i/d_model)*-ln(10000.0)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        #每个token的位置索引pos*每个维度的缩放因子 再套上sin得到偶数维度的位置编码
        pe[:,0::2] = torch.sin(position*div_term)
        #每个token的位置索引pos*每个维度的缩放因子 再套上cos得到奇数维度的位置编码
        pe[:,1::2]=torch.cos(position*div_term)
        #增加batch维度，1，max——len，d_model，方便后续与输入embedding进行相加
        pe = pe.unsqueeze(0)
        #注册buffer，把位置编码pe存在模型里面，不参与训练，但是随着模型保存/加载
        self.register_buffer('pe',pe)
    def forward(self,x):
        #X :输入embedding 形状 batch,seq_len,d_model
        seq_len = x.size(1)
        #每个token的embedding加上对应位置的编码
        #self.pe[:,:seq_len,:]取前seq_len个位置，形状会变成1，seq_len,d_model,可以和输入x对齐
        #x+self.pe[:,:seq_len,:]: batch,seq_len,d_model;embedding加上编码位置，transformer就可以知道token在什么位置
        #位置编码覆盖batch
        return x + self.pe[:,:seq_len,:]


class Encoder(nn.Module):
    def __init__(self,vocab_size,d_model,n_heads,num_layers,d_ff,dropout=0.1,max_len=5000):
        super().__init__()
        #词嵌入层，vocab_size是词表大小，包含不同token的总数 
        #将输入的token_ID(对原始文本分词得到词表，不同词对应不同ID)转换成连续向量，维度d_model
        self.embedding = nn.Embedding(vocab_size,d_model)
        #位置编码加入序列中token的位置信息
        self.pos_encodind = PositionalEncoding(d_model,max_len)

        #构建编码器堆叠结构
        #堆叠num_layers个encoder
        #nn.ModuleList 为网络层准备的列表 用来存放多个子模块
        #列表推导式，用来生成num_layer个encoder
        self.layers = nn.ModuleList([
            EncoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(num_layers)
        ])
    def forward(self,src,src_mask=None):
        #将输入token ID 转换成 embedding向量
        #输出 shape,batch,seq_len,d_model
        #乘上 sqrt(d_model),进行缩放，让后续注意力计算更稳定
        out = self.embedding(src)*math.sqrt(self.embedding.embedding_dim)
        #经过位置编码
        out=self.pos_encoding(out)
        #逐层经过encoderlayer
        for layer in self.layers:
            out =layer(out,src_mask)#self_attn+ffn

        return out #返回编码后的输出 batch,seq_len,d_model
            #这个输出是memory
class Decoder(nn.Module):
    def __init__(self,vocab_size,d_model,n_heads,num_layers,d_ff,dropout=0.1,max_len=5000):
        super().__init__()
        #将目标序列的token id 转换为向量 维度为d_model
        self.embedding=nn.Embedding(vocab_size,d_model)
        self.pos_encding = PositionalEncoding(d_model,max_len)
        #定有解码器列表
        self.layers = nn.ModuleList([
            DecoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(num_layers)
        ])
        #输出投影层 将decoder的输出映射回原词汇表的大小，从而得到 每个token预测分布
        self.fc_out = nn.Linear(d_model,vocab_size)
    def forward(self,tgt,memory,tgt_mask=None,memory_mask=None):
        #tgt 目标序列 解码器的输入 memory 编码器的输出 也叫上下文信息
        #tgt_mask 目标序列的mask 用于屏蔽未来的位置 memory_mask :用来屏蔽pad
        out = self.embedding(tgt)* math.sqrt(self.embedding.embedding_dim)
        #添加位置编码
        out = self.pos_encoding(out)
        #逐层经过 decoderlayer
        for layer in self.layers:
            out = layer(out,memory,tgt_mask,memory_mask)
            #将解码器最后一层输出的隐藏向量映射回原汇表的维度，得到每个token的预测向量
        return self.fc_out(out)
    

class Transformer(nn.Module):
    def __init__(self, 
                 src_vocab, #原语言词表大小
                 tgt_vocab,# 目标语言词表大小
                 d_model=512,#embedding向量维度
                 n_heads=8,#多头注意力的头数
                 num_encoder_layers=6,
                 num_decoder_layers=6,
                 d_ff=2048,
                 dropout=0.1,
                 max_len=5000
                 ):
        super().__init__() 
        #编码器 将源语言token编码为上下文表示
        self.encoder =Encoder(src_vocab,d_model,n_heads,num_encoder_layers,d_ff,dropout,max_len
                              )
        #解码器 根据编码器的输出和目标语言输入生成预测
        self.decdoer = Decoder(src_vocab,d_model,n_heads,num_decoder_layers,d_ff,dropout,max_len
                              )
    def forward(self,src,tgt,src_mask=None,tgt_mask=None,memory_mask=None):
        #编码器前向传播 src_mask用来屏蔽pad
        memory=self.encoder(src,src_mask)
        #解码器前向传播 tgt_mask用来屏蔽未来token
        out = self.decoder(tgt,memory,tgt_mask,memory_mask)
        #返回tansformer输出 batch，seq_len_tgt,tht_vocab
        return out
    
def generate_mask(size):
    #torch.triu(torch.ones(size,size),diagonal=1)#生成上三角，不含对角线
    mask=torch.triu(torch.ones(size,size),diagonal=1).bool()
    # 这样做的目的是明确生成了上三角（需要屏蔽的位置），然后通过mask==0得到可见部分
    return mask ==0 #true可见 False屏蔽
    
src_vocab = 10000
tgt_vocab = 10000
model =Transformer(src_vocab,tgt_vocab)
src = torch.randint(0,src_vocab,(32,10))#原序列batch=32，src_len=10 每个元素是tokenid
src = torch.randint(0,tgt_vocab,(32,20))#原序列batch=32，src_len=20 每个元素是tokenid
#tgt.size(1)取目标序列长度
tgt_mask = generate_mask(tgt.size(1)).to(tgt.device)
out=model(src,tgt,tgt_mask=tgt_mask)#前向传播
#每个目标token 对应词表中的概率预测
print(out.shape)#batch tgt_len tgt_vocab