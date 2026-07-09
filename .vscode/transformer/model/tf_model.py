import config
import math
import copy
from torch.autograd import Variable

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = config.device

"""

将输入的离散词索引转换为连续的向量表示
例如，将此表中的第5个词映射为一个512维的向量
"""

class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        #初始化方法，传入模型的维度d_model和词汇表大小vocab
        super(Embeddings, self).__init__()
        # Embedding层，将词汇表的大小映射为d_model维的向量
        self.lut = nn.Embedding(vocab, d_model)  # lookup table
        self.d_model = d_model

    def forward(self, x):
        #返回x对应的embedding矩阵（乘---）
        #保证词向量的方差，适应后续层训练
        return self.lut(x) * math.sqrt(self.d_model)
    
    
    
###添加位置编码

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,dropout,max_len=5000):
        super(PositionalEncoding,self).__init__()
        self.dropout= nn.Dropout(p=dropout)
        
        
        #初始化一个size为max_len*embedding维度的全零矩阵
        #来存放所有小于这个长度位置对应的positional embedding
        pe = torch.zeros(max_len,d_model,device=DEVICE)
        #生成一个位置下标的tensor矩阵（每一行都是一个位置下标）
        position =torch.arange(0,max_len,device=DEVICE).unsqueeze(1)
        #幂运算太多 用exp和log转换公式中pos下面要除的分母
        div_term= torch.exp(torch.arange(0,d_model,2,device=DEVICE)*-(math.log(10000.0)/d_model))

        #根据公式计算各位置在各embedding维度上的位置纹理值，传入到pe矩阵中
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)

        #加一个维度，使得pe维度变为 1*max_len*d_model
        #方便后续与一个batch的句子所有词的embedding批量相加
        pe= pe.unsqueeze(0)
        #注册
        self.register_buffer("pe",pe)
    
    def forward(self,x):
        #将一个batch的句子所有词的embedding与已经构建好的positional embedding相加
        #（按照该批次数据的最大句子长度来取对应所需要的那些positional embedding值）
        x = x +Variable(self.pe[:,:x.size(1)],requires_grad=False)
        return self.dropout(x)
     

"""
#注意力机制
"""

def attention(query,key,value,mask=None,dropout=None):
    #将query矩阵的最后一维作为d_k
    d_k=query.size(-1)

    #将key的最后两个维度转置，与query矩阵相乘，除d_K开根号
    scores=torch.matmul(query,key.transpose(-2,-1))/math.sqrt(d_k)
    #如果存在要进行mask的内容，则将那些为0部分替换成一个很大的负数
    if mask is not None:
        scores=scores.masked_fill(mask == 0,-1e9)

    #将mask后的attention矩阵按照最后一个维度进行softmax
    p_attn=F.softmax(scores,dim=-1)
    #如果dropout参数设置为空，则进行dropout操作
    if dropout is not None:
        p_attn =dropout(p_attn)
    #最后返回注意力矩阵和value乘积，以及注意力矩阵
    return torch.matmul(p_attn,value),p_attn 

class MultiHeadedAttention(nn.Module):
    def __init__(self,h,d_model,dropout=0.1):
        super(MultiHeadedAttention,self).__init__()
        #保证可以整除
        assert d_model % h ==0
        self.d_k = d_model//h
        self.h=h
        #定义四个全连接层，为wq，wk，wv，和多头矩阵concat之后进行变化的矩阵
        self.linears=clones(nn.Linear(d_model,d_model),4)
        self.attn=None
        self.dropout=nn.Dropout(p=dropout)
    def forward(self,query,key,value,mask=None):
        if mask is not None:
              mask = mask.unsqueeze(1)
            #query的第一个维度为batch size
        nbatches = query.size(0)
        #将embedding层乘wq wk wv矩阵（全连接）
        #并将结果拆成h块,第二，三维度互换
        query,key,value =[l(x).view(nbatches,-1,self.h,self.d_k).transpose(1,2)
                          for l,x in zip (self.linears,(query,key,value))]
        #调用上述定于的atttention函数计算得到h个注意力矩阵和value的成绩，以及注意力矩阵
        x,self.attn=attention(query,key,value,mask=mask,dropout=self.dropout)
        #将h个多头注意力矩阵concat起来（先把h变回到第三维的位置）
        x=x.transpose(1,2).contiguous().view(nbatches,-1,self.h*self.d_k)
        #使用self.linears中构造的最后一个全连接来存放变换后的矩阵进行返回
        return self.linears[-1](x)
    

##层归一化
class LayerNorm(nn.Module):
    def __init__(self,features,eps=1e-6):
        super(LayerNorm,self).__init__()
        self.a_2=nn.Parameter(torch.ones(features))
        self.b_2=nn.Parameter(torch.zeros(features))
        self.eps=eps

    def forward(self,x):
        #按照最后一个维度计算均值方差
        #keepdim=T 保证输入输出维度相同
        mean=x.mean(-1,keepdim=True)
        std=x.std(-1,keepdim = True)

        #返回Layer Norm的结果
        #Layer Norm公式：y = a*(x- mean)/sqrt(std^2+eps)+b
        return self.a_2*(x-mean)/torch.sqrt(std ** 2+self.eps)+self.b_2
    

class PositionwiseFeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout=0.1):
        """
    位置前馈神经网络初始化参数
    d_model:模型的输入维度
    d_ff:前馈神经网络中间层维度
    dropout：dropout概率 默认0.1
    """
        super(PositionwiseFeedForward,self).__init__()
        self.w_1 = nn.Linear(d_model,d_ff)
        self.w_2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(dropout)
        
        def forward(self,x):
            return self.w_2(self.dropout(F.relu(self.w_1(x))))
            

class SublayerConnection(nn.Module):
    """
    把Multi-head attention 和 Feed Forward层
    连在一起只不过每层输出之后都要先做Layer Norm再残差连接
    sublayer是lambda函数
    """
    def __init__(self,size,dropout):
        super(SublayerConnection,self).__init__()
        self.norm = LayerNorm(size)
        self.dropout=nn.Dropout(dropout)
        """
        sublayer参数为核心组件
        代表具体处理层(传参)，通过这种设计实现了代码的模块化和灵活性
        """
    def forward(self,x,sublayer):
         return x + self.dropout(sublayer(self.norm(x)))
        

class EncoderLayer(nn.Module): 
    def __init__(self,size,self_attn,feed_forward,dropout):
        #self_attn输入注意力机制(自己传)
        #feed_forward输入前馈神经网络（自己传）
        super(EncoderLayer,self).__init__()
        self.self_attn=self_attn
        self.feed_forward = feed_forward
        #SublayerConnection的作用就是把multi和ffn连在一起
        #只不过每一层输出之后都要先做Layer Norm再残差连接
        self.sublayer=clones(SublayerConnection(size,dropout),2)
        self.size =size

    def forward(self,x,mask):
        #先输入x，将norm(x)同时作为qkv输入进self_attn （因为SublayerConnection 只传一个参数，所以lambda x（1个，符合）:构造三个参数传进去）
        x=self.sublayer[0](x,lambda x:self.self_attn(x,x,x,mask))
        #得到的结果x直接作为下一层输入
        return self.sublayer[1](x,self.feed_forward)
    
class Encoder(nn.Module):
    #layer = EncoderLayer
    #N=6
    def __init__(self, layer,N):
        super(Encoder,self).__init__()
        self.layers = clones(layer,N)
        self.norm=LayerNorm(layer.size)
    def forward(self,x,mask):
        """
        使用循环连续encoder N
        这里的Encoderlayer会接受一个对于输入的attention mask处理
        """
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)
    
class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn,src_attn,feed_forward,dropout):
        super(DecoderLayer,self).__init__()
        self.size=size
        self.self_attn=self_attn
        self.src_attn=src_attn
        self.feed_forward=feed_forward
        self.sublayer= clones(SublayerConnection(size,dropout),3)

    def forward(self,x,memory,src_mask,tgt_mask):
        x=self.sublayer[0](x,lambda x:self.self_attn(x,x,x,tgt_mask))
        x=self.sublayer[1](x,lambda x:self.src_attn(x,memory,memory,src_mask))
        return self.sublayer[2](x,self.feed_forward)
    
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder,self).__init__()
        self.layers=clones(layer,N)
        self.norm=LayerNorm(layer.size)
    def forward(self,x,memory,src_mask,tgt_mask):
        """
        使用循环连续encoder N
        这里的decoderlayer会接受一个对于输入的attention mask处理
        """
        for layer in self.layers:
            x=layer(x,memory,src_mask,tgt_mask)
            return self.norm

class Generator(nn.Module):
    def __init__(self, d_model,vocab):
        super(Generator,self).__init__()
        self.proj=nn.Linear(d_model,vocab)

    def forward(self,x):
        return F.log_softmax(self.proj(x),dim=-1)
    

class Transformer(nn.Module):
    def __init__(self, encoder,decoder,src_embed,tgt_embed,generator):
        super(Transformer,self).__init__()
        self.encoder=encoder
        self.decoder=decoder
        self.src_embed=src_embed
        self.tgt_embed=tgt_embed
        self.generator=generator
    def encode(self,src,src_mask):
        return self.encoder(self.src_embed(src),src_mask)
    def decode(self,memory,src_mask,tgt,tgt_mask):
        return self.decoder(self.tgt_embed(tgt),memory,src_mask,tgt_mask)
    def forward(self,src,tgt,src_mask,tgt_mask):
        return self.decode(self.encode(src,src_mask),src_mask,tgt,tgt_mask)
    
def make_model(src_vocab,tgt_vocab,N=6,d_model=512,d_ff=2048,h=8,dropout=0.1):
    c = copy.deepcopy
    #实例化Attention对象
    attn=MultiHeadedAttention(h,d_model).to(DEVICE)
    #实例化FeedForward对象
    ff = PositionwiseFeedForward(d_model,d_ff,dropout).to(DEVICE)
    #实例化PositionalEncoding对象
    position = PositionalEncoding(d_model,dropout).to(DEVICE)

    model =Transformer(
        Encoder(EncoderLayer(d_model,c(attn),c(ff),dropout).to(DEVICE),N).to(DEVICE),
        Decoder(DecoderLayer(d_model,c(attn),c(attn),c(ff),dropout).to(DEVICE),N).to(DEVICE),
        nn.Sequential(Embeddings(d_model,src_vocab).to(DEVICE),c(position)),
        nn.Sequential(Embeddings(d_model,tgt_vocab).to(DEVICE),c(position)),
        Generator(d_model,tgt_vocab)).to(DEVICE)
        
    for p in model.parameters():
        if p.dim()>1:
            nn.init.xavier_uniform_(p)
    return model.to(DEVICE)

            
