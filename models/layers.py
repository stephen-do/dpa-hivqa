import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttentionLayer(nn.Module):
    def __init__(self, fusion_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(fusion_dim)
        self.norm_kv = nn.LayerNorm(fusion_dim)
        
        self.attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )
        
        self.norm_post = nn.LayerNorm(fusion_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 4, fusion_dim),
            nn.Dropout(dropout)
        )
        
        self.norm_ffn = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key_value, key_padding_mask=None):
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        
        attn_out, _ = self.attention(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask
        )
        
        h = query + self.dropout(attn_out)
        h = self.norm_post(h)
        
        ffn_out = self.ffn(h)
        h = h + self.dropout(ffn_out)
        h = self.norm_ffn(h)
        
        return h


class AttentionPooling(nn.Module):
    def __init__(self, fusion_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 1)
        )
    
    def forward(self, features):
        attn_scores = self.attention(features)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = (features * attn_weights).sum(dim=1)
        return pooled