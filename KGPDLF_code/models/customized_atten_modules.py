import torch
import torch.nn as nn
import math
import copy

def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, qk_dim, v_in_dim, v_dim, multi_dim, dropout=0.03):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        self.d_model = d_model
        self.multi_dim = multi_dim
        self.d_k = qk_dim
        self.d_v = v_dim
        self.v_in_dim = v_in_dim
        self.h = h
        self.linears = nn.ModuleList([
                        nn.Linear(self.d_model, self.h*self.d_k), # this one for (q)uery and (k)ey calcualtion
                        nn.Linear(self.d_model, self.h*self.d_k), # this one for (q)uery and (k)ey calcualtion
                        nn.Linear(self.v_in_dim, self.h*self.d_v), # this one for (v)alue (multihead) calcualtion
                        nn.Linear(self.h*self.d_v, self.multi_dim),# this one for multihead output calcualtion (Z matrix) 
                        ]) 
        self.attn = None
        self.conv_layer = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=(1, 1))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None): 
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0) # batch first
        qk_tongdao = torch.cat((key.unsqueeze(3),query.expand(-1,key.shape[1],-1).unsqueeze(3)),dim=-1)
        qk_tongdao = qk_tongdao.permute(0, 3, 1, 2)
        out_qk = self.conv_layer(qk_tongdao).squeeze(1)
        out_qk = torch.sigmoid_(out_qk)
        query,key = [self.linears[i](x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2) for i,x in enumerate([out_qk,out_qk])] 
        value = self.linears[-2](value).view(nbatches, -1, self.h, self.d_v).transpose(1, 2)
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_v)
        )

        z_matrix = self.linears[-1](x) # (batch_size, target_seq_lenght, multi_dim)
        layer_norm = torch.nn.LayerNorm(z_matrix.size()).cuda() 
        z_matrix = layer_norm(z_matrix)

        return z_matrix

class FeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model,multiatt_dim, d_ff, dropout=0):
        super(FeedForward, self).__init__()
        self.w_1 = nn.Linear(multiatt_dim, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
    
class Generator(nn.Module): 

    def __init__(self, d_model, output_dim): # output_dim = the number of observed roads
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = torch.mean(x,dim=1,keepdim=True)
        output = self.proj(x)
        return output
    
class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2 
    
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        return self.dropout(sublayer(x)) 

class EncoderLayer(nn.Module):
    "Encoder is made up of self-attn and feed forward (defined below)"

    def __init__(self, size, attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.attn = attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 1)
        self.size = size

    def forward(self, x, mask): 
        x = self.sublayer[0](x, lambda x: self.attn(x[0], x[1], x[2], mask))
        return x

class Encoder(nn.Module):
    "Core encoder is a stack of N layers"

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, mask)
        return x
    
class Model(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many
    other models.
    """
    def __init__(self, encoder, generator):
        super(Model, self).__init__()
        self.encoder = encoder
        self.generator = generator

    def forward(self, src, src_mask=None):
        "Take in and process masked src and target sequences."
        encoder_output = self.encode(src, src_mask)
        output = self.generator(encoder_output)
        return output

    def encode(self, src, src_mask):
        return self.encoder(src, src_mask)

def layer_normlazition(in_tensor):
    layer_norm = torch.nn.LayerNorm(in_tensor.size()).cuda()
    return layer_norm(in_tensor)