import torch
import torch.nn as nn
import torch.nn.functional as F
from health_multimodal.image.model.pretrained import get_biovil_t_image_encoder
from health_multimodal.text.utils import get_biovil_t_bert
from models.layers import CrossAttentionLayer, AttentionPooling


class GatingNetwork(nn.Module):
    """
    Gating network that learns to dynamically weight the contributions 
    from global and patch branches based on the input features.
    """
    def __init__(self, fusion_dim, num_branches=2, dropout=0.1):
        super().__init__()
        self.num_branches = num_branches
        
        # Input: concatenated features from both branches
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * num_branches, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_branches),
            # Softmax will be applied in forward to get weights summing to 1
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.gate:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, *branch_features):
        """
        Args:
            branch_features: tuple of tensors, each (B, fusion_dim)
        Returns:
            gate_weights: (B, num_branches) - weights for each branch
        """
        # Concatenate all branch features
        concat_features = torch.cat(branch_features, dim=-1)  # (B, fusion_dim * num_branches)
        
        # Compute gate logits and apply softmax
        gate_logits = self.gate(concat_features)  # (B, num_branches)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (B, num_branches)
        
        return gate_weights


class RadReStructHiML(nn.Module):
    """
    Dual-branch model with Gating Mechanism for fusion.
    
    Instead of stacking ensemble (meta-classifier on concatenated logits),
    this model uses a learned gating network to dynamically weight the 
    contributions from global-to-text and patch-to-text branches.
    
    The gating weights are computed based on the fused features, allowing
    the model to adaptively choose which branch to trust more for each input.
    """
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
        
        # Level embedding for hierarchy-aware processing
        self.level_embedding = nn.Embedding(3, self.fusion_dim)
        
        # Two separate classifiers for each branch
        self.dropout = nn.Dropout(getattr(args, 'classifier_dropout', 0.1))
        self.classifier_global_to_text = nn.Linear(self.fusion_dim, args.num_classes)
        self.classifier_patch_to_text = nn.Linear(self.fusion_dim, args.num_classes)
        
        # Gating Network: learns to weight the two branches dynamically
        self.gating_network = GatingNetwork(
            fusion_dim=self.fusion_dim,
            num_branches=2,
            dropout=getattr(args, 'classifier_dropout', 0.1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in [self.image_proj, self.text_proj]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        
        # Initialize both classifiers
        nn.init.xavier_uniform_(self.classifier_global_to_text.weight)
        if self.classifier_global_to_text.bias is not None:
            nn.init.zeros_(self.classifier_global_to_text.bias)
        
        nn.init.xavier_uniform_(self.classifier_patch_to_text.weight)
        if self.classifier_patch_to_text.bias is not None:
            nn.init.zeros_(self.classifier_patch_to_text.bias)
        
        for pool_module in [self.global_text_pool, self.patch_text_pool]:
            for module in pool_module.attention:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        for emb_module in [self.level_embedding]:
            nn.init.xavier_uniform_(emb_module.weight)
    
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
        
        # ============ Image Encoding ============
        image_output = self.image_encoder(img)
        
        # Global features: (B, 128) -> (B, 1, 256)
        global_features = image_output.projected_global_embedding
        global_proj = self.image_proj(global_features).unsqueeze(1)
        global_proj = self.image_proj_norm(global_proj)
        
        # Patch features: (B, 128, H, W) -> (B, H*W, 256)
        patch_embeddings = image_output.projected_patch_embeddings
        B, C, H, W = patch_embeddings.shape
        patch_embeddings = patch_embeddings.flatten(2).transpose(1, 2)
        
        patch_proj = self.image_proj(patch_embeddings)
        patch_proj = self.image_proj_norm(patch_proj)
        
        # ============ Text Encoding ============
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
        
        # Add level embedding for hierarchy awareness
        level_embed = self.level_embedding(level_ids).unsqueeze(1)  # (B, 1, fusion_dim)
        text_proj = text_proj + level_embed
        
        key_padding_mask = (q_attn_mask == 0)
        
        # ============ Branch 1: Global to Text Attention ============
        # Global image feature queries text features
        global_text_out = self.global_to_text_attn(global_proj, text_proj, key_padding_mask)
        global_text_feature = self.global_text_pool(global_text_out)  # (B, fusion_dim)
        
        # ============ Branch 2: Patch to Text Attention ============
        # Patch image features query text features
        patch_text_out = self.patch_to_text_attn(patch_proj, text_proj, key_padding_mask)
        patch_text_feature = self.patch_text_pool(patch_text_out)  # (B, fusion_dim)
        
        # ============ Compute Logits from Each Branch ============
        global_text_dropped = self.dropout(global_text_feature)
        logits_global = self.classifier_global_to_text(global_text_dropped)  # (B, num_classes)
        
        patch_text_dropped = self.dropout(patch_text_feature)
        logits_patch = self.classifier_patch_to_text(patch_text_dropped)  # (B, num_classes)
        
        # ============ Gating Mechanism ============
        # Compute gate weights based on the fused features (before dropout)
        gate_weights = self.gating_network(global_text_feature, patch_text_feature)  # (B, 2)
        
        # Weighted combination of logits
        # gate_weights[:, 0] -> weight for global branch
        # gate_weights[:, 1] -> weight for patch branch
        logits = (
            gate_weights[:, 0:1] * logits_global + 
            gate_weights[:, 1:2] * logits_patch
        )  # (B, num_classes)
        
        return logits
    
    def forward_with_gate_weights(self, img, input_ids, q_attn_mask, token_type_ids_q=None, level_ids=None):
        """
        Forward pass that also returns the gate weights for analysis/visualization.
        Useful for understanding which branch the model relies on for different inputs.
        """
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
        level_embed = self.level_embedding(level_ids).unsqueeze(1)
        text_proj = text_proj + level_embed
        
        key_padding_mask = (q_attn_mask == 0)
        
        global_text_out = self.global_to_text_attn(global_proj, text_proj, key_padding_mask)
        global_text_feature = self.global_text_pool(global_text_out)
        
        patch_text_out = self.patch_to_text_attn(patch_proj, text_proj, key_padding_mask)
        patch_text_feature = self.patch_text_pool(patch_text_out)
        
        global_text_dropped = self.dropout(global_text_feature)
        logits_global = self.classifier_global_to_text(global_text_dropped)
        
        patch_text_dropped = self.dropout(patch_text_feature)
        logits_patch = self.classifier_patch_to_text(patch_text_dropped)
        
        gate_weights = self.gating_network(global_text_feature, patch_text_feature)
        
        logits = (
            gate_weights[:, 0:1] * logits_global + 
            gate_weights[:, 1:2] * logits_patch
        )
        
        return logits, gate_weights, logits_global, logits_patch
