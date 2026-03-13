import torch
import torch.nn as nn
from health_multimodal.image.model.pretrained import get_biovil_t_image_encoder
from health_multimodal.text.utils import get_biovil_t_bert
from models.layers import CrossAttentionLayer, AttentionPooling


class RadReStructHiML(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        print("Loading BioViL-T image encoder...")
        self.image_encoder = get_biovil_t_image_encoder()
        self.image_embed_dim = 128
        
        # Freeze image encoder to prevent overfitting on pretrained weights
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        
        _, self.text_encoder = get_biovil_t_bert()
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        self.text_embed_dim = self.text_encoder.config.hidden_size
        
        self.fusion_dim = 256
        self.image_proj = nn.Linear(self.image_embed_dim, self.fusion_dim)
        self.text_proj = nn.Linear(self.text_embed_dim, self.fusion_dim)
        
        self.image_proj_norm = nn.LayerNorm(self.fusion_dim)
        self.text_proj_norm = nn.LayerNorm(self.fusion_dim)
        
        # Global to text attention (reversed from text to global)
        self.global_to_text_attn = CrossAttentionLayer(
            fusion_dim=self.fusion_dim,
            num_heads=8,
            dropout=getattr(args, 'hidden_dropout_prob', 0.1)
        )
        
        # Patch to text attention
        self.patch_to_text_attn = CrossAttentionLayer(
            fusion_dim=self.fusion_dim,
            num_heads=8,
            dropout=getattr(args, 'hidden_dropout_prob', 0.1)
        )
        
        self.global_text_pool = AttentionPooling(
            fusion_dim=self.fusion_dim,
            dropout=getattr(args, 'hidden_dropout_prob', 0.1)
        )
        
        self.patch_text_pool = AttentionPooling(
            fusion_dim=self.fusion_dim,
            dropout=getattr(args, 'hidden_dropout_prob', 0.1)
        )
        
        # Remove fusion_proj as we'll have separate classifiers
        # self.level_embedding = nn.Embedding(3, self.fusion_dim)
        
        self.fusion_proj = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            nn.LayerNorm(self.fusion_dim),
            nn.GELU(),
            nn.Dropout(getattr(args, 'hidden_dropout_prob', 0.1))
        )        
        self.dropout = nn.Dropout(getattr(args, 'classifier_dropout', 0.1))
        self.classifier = nn.Linear(self.fusion_dim, args.num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in [self.image_proj, self.text_proj]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)
        
        for pool_module in [self.global_text_pool, self.patch_text_pool]:
            for module in pool_module.attention:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        # for emb_module in [self.level_embedding]:
        #     nn.init.xavier_uniform_(emb_module.weight)
    
    def forward(self, img, input_ids, q_attn_mask, token_type_ids_q=None, level_ids=None):
        device = img.device
        if input_ids.device != device:
            input_ids = input_ids.to(device)
        if q_attn_mask.device != device:
            q_attn_mask = q_attn_mask.to(device)
        if token_type_ids_q is not None and token_type_ids_q.device != device:
            token_type_ids_q = token_type_ids_q.to(device)
        if level_ids is not None and level_ids.device != device:
            level_ids = level_ids.to(device)
        
        image_output = self.image_encoder(img)
        
        global_features = image_output.projected_global_embedding
        global_proj = self.image_proj(global_features).unsqueeze(1)
        global_proj = self.image_proj_norm(global_proj)
        
        patch_embeddings = image_output.projected_patch_embeddings
        B, C, H, W = patch_embeddings.shape
        patch_embeddings = patch_embeddings.flatten(2).transpose(1, 2)
        
        patch_proj = self.image_proj(patch_embeddings)
        patch_proj = self.image_proj_norm(patch_proj)
        
        text_encoder_args = {
            'input_ids': input_ids,
            'attention_mask': q_attn_mask,
            'output_hidden_states': True,
            'return_dict': True
        }
        
        if token_type_ids_q is not None:
            text_encoder_args['token_type_ids'] = token_type_ids_q
        
        text_output = self.text_encoder(**text_encoder_args)
        text_features = text_output.last_hidden_state
        
        text_proj = self.text_proj(text_features)
        text_proj = self.text_proj_norm(text_proj)
        # level_embed = self.level_embedding(level_ids).unsqueeze(1) # (Batch, 1, Dim)
        # text_proj = text_proj + level_embed
        
        key_padding_mask = (q_attn_mask == 0)
        
        # Global to text attention (global queries text)
        global_text_out = self.global_to_text_attn(global_proj, text_proj, key_padding_mask)
        global_text_feature = self.global_text_pool(global_text_out)
        
        # Patch to text attention (patch queries text)
        patch_text_out = self.patch_to_text_attn(patch_proj, text_proj, key_padding_mask)
        patch_text_feature = self.patch_text_pool(patch_text_out)
        
        fused = torch.cat([global_text_feature, patch_text_feature], dim=-1)
        h = self.fusion_proj(fused)
        
        h = self.dropout(h)
        logits = self.classifier(h)
        
        return logits
