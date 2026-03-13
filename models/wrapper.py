import pytorch_lightning as pl
import torch
import torch.nn as nn
import json
from data_utils import custom_collate
from data_utils.data_radrestruct import RadReStructEval, get_targets_for_split
from evaluation.evaluator_radrestruct import AutoregressiveEvaluator
from evaluation.predict_autoregressive import predict_autoregressive_VQA
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss


class ModelWrapper(pl.LightningModule):
    """PyTorch Lightning wrapper for training and evaluation."""
    def __init__(self, args, train_df=None, val_df=None):
        super(ModelWrapper, self).__init__()
        self.args = args
        if args.model == 'my':
            from models.model import RadReStructHiML
        elif args.model == 'global':
            from models.model_global import RadReStructHiML
        elif args.model == 'patch':
            from models.model_patch import RadReStructHiML
        elif args.model == 'dual':
            from models.model_dual import RadReStructHiML
        elif args.model == 'gate':
            from models.model_gate import RadReStructHiML
        else:
            raise ValueError(f"Unknown model type: {args.model}")
        self.model = RadReStructHiML(args)
        self.train_df = train_df
        self.val_df = val_df
        self.test_data_train = get_targets_for_split('train', limit_data=30)
        self.test_data_val = get_targets_for_split('val', limit_data=None)
        self.train_ar_evaluator_vqa = AutoregressiveEvaluator()
        self.val_ar_evaluator_vqa = AutoregressiveEvaluator()
        
        # Image transforms compatible with BioViL-T
        # BioViL-T was trained with specific normalization
        self.transforms = transforms.Compose([
            transforms.Resize((args.resize_size, args.resize_size)),
            transforms.CenterCrop(args.image_res),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.ar_valdataset = RadReStructEval(tfm=self.transforms, mode='val', args=args, limit_data=None)
        self.ar_val_loader_vqa = DataLoader(self.ar_valdataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                            collate_fn=custom_collate)
        self.ar_traindataset = RadReStructEval(tfm=self.transforms, mode='train', args=args, limit_data=30)
        self.ar_train_loader_vqa = DataLoader(self.ar_traindataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                            collate_fn=custom_collate)

        pos_weights_path = 'data/radrestruct/all_pos_weights.json'
        with open(pos_weights_path, 'r') as f:
            self.pos_weight = torch.tensor(json.load(f), dtype=torch.float32)

        self.loss_fn = BCEWithLogitsLoss(pos_weight=self.pos_weight, reduction="none")
        
        # Level importance scheduling to prevent catastrophic forgetting
        self.level_weight_strategy = getattr(args, 'level_weight_strategy', 'retention')
        print(f"Using level weight strategy: {self.level_weight_strategy}")

        with open('data/radrestruct/answer_options.json', 'r') as f:
            self.answer_options = json.load(f)
        
        # Mask for global branch (Level 0-1): Only yes/no

        self.train_preds = []
        self.val_preds = []
        self.val_infos = []
        self.val_soft_scores = []
        self.val_gen_preds = []
        self.train_gen_preds = []
        self.train_targets = []
        self.train_soft_scores = []
        self.train_infos = []
        self.train_gen_labels = []
        self.val_targets = []
        self.val_gen_labels = []
        self.train_answer_types = []
        self.val_answer_types = []

        with open('data/radrestruct/answer_options.json', 'r') as f:
            self.answer_options = json.load(f)

    def get_masked_loss(self, loss, mask, targets, path_pos_weight=None):

        if path_pos_weight is not None:
            # for pos predictions multiply loss with path_pos_weight, for negatives with 1 (no change)
            loss = (targets * loss * path_pos_weight) + ((1 - targets) * loss)

        # get mean loss when only considering non-masked options
        masked_loss = loss.masked_select(mask).mean()

        return masked_loss
    
    def get_level_weights(self, level_ids, epoch):
        """Dynamic level weighting to prevent catastrophic forgetting.
        
        Args:
            level_ids: Tensor of hierarchy levels (0=L1 existence, 1=L2 identification, 2=L3 attributes)
            epoch: Current training epoch
            
        Returns:
            Tensor of weights for each sample based on its hierarchy level
        """
        if self.level_weight_strategy == 'curriculum':
            # Curriculum learning: gradually shift focus from simple to complex levels
            # Early epochs focus on Level 0 (existence), later epochs on Level 2 (attributes)
            progress = min(epoch / 30.0, 1.0)  # Normalize by ~30 epochs
            
            weights = torch.ones_like(level_ids, dtype=torch.float32)
            # Level 0: high weight initially, gradually decrease
            weights[level_ids == 0] = 2.0 - progress  # 2.0 → 1.0
            # Level 1: medium weight with slight increase
            weights[level_ids == 1] = 1.5 - 0.5 * progress  # 1.5 → 1.0
            # Level 2: low weight initially, gradually increase
            weights[level_ids == 2] = 1.0 + progress  # 1.0 → 2.0
            
        elif self.level_weight_strategy == 'balanced':
            # Balanced approach: maintain consistent importance across levels
            # Higher weight for simpler levels to prevent forgetting
            weights = torch.ones_like(level_ids, dtype=torch.float32)
            weights[level_ids == 0] = 1.5  # Level 0 (existence) - keep important
            weights[level_ids == 1] = 1.3  # Level 1 (identification) - medium
            weights[level_ids == 2] = 1.0  # Level 2 (attributes) - baseline
            
        elif self.level_weight_strategy == 'focal':
            # Focal approach: higher weight for harder levels that model struggles with
            # This can be extended with actual performance tracking
            progress = min(epoch / 20.0, 1.0)
            weights = torch.ones_like(level_ids, dtype=torch.float32)
            weights[level_ids == 0] = 1.2  # Always keep some weight
            weights[level_ids == 1] = 1.0 + 0.5 * progress  # 1.0 → 1.5
            weights[level_ids == 2] = 1.0 + progress  # 1.0 → 2.0

        elif self.level_weight_strategy == 'retention':
            # Retention strategy: Focus on hard levels later, but KEEP Level 0 high to prevent forgetting
            progress = min(epoch / 30.0, 1.0)
            weights = torch.ones_like(level_ids, dtype=torch.float32)
            
            # Level 0 (Existence): Keep high weight constant (do not decrease)
            weights[level_ids == 0] = 2.0 
            
            # Level 1 (Identification): Moderate increase
            weights[level_ids == 1] = 1.2 + 0.3 * progress  # 1.2 → 1.5
            
            # Level 2 (Attributes): Start low, increase significantly (Curriculum)
            weights[level_ids == 2] = 1.0 + 1.0 * progress  # 1.0 → 2.0
                        
        else:
            # Default: uniform weighting
            weights = torch.ones_like(level_ids, dtype=torch.float32)
            
        return weights

    def forward(self, img, input_ids, q_attn_mask, token_type_ids_q, level_ids=None):
        return self.model(img, input_ids, q_attn_mask, token_type_ids_q, level_ids)

    def training_step(self, batch, batch_idx, dataset="radrestruct"):
        img, question_token, q_attention_mask, target, token_type_ids_q, info, mask, level_ids = batch

        # Ensure all tensors are on the correct device
        device = img.device  # img should already be on correct device via PL
        if question_token.device != device:
            question_token = question_token.to(device)
        if q_attention_mask.device != device:
            q_attention_mask = q_attention_mask.to(device)
        if token_type_ids_q is not None and token_type_ids_q.device != device:
            token_type_ids_q = token_type_ids_q.to(device)
        if level_ids is not None and level_ids.device != device:
            level_ids = level_ids.to(device)

        # Ensure question_token and masks are shaped (batch, seq)
        if question_token.dim() == 3 and question_token.size(1) == 1:
            question_token = question_token.squeeze(1)
        else:
            question_token = question_token.view(question_token.size(0), -1)

        if q_attention_mask.dim() == 3 and q_attention_mask.size(1) == 1:
            q_attention_mask = q_attention_mask.squeeze(1)
        else:
            q_attention_mask = q_attention_mask.view(q_attention_mask.size(0), -1)

        logits = self(img, question_token, q_attention_mask, token_type_ids_q, level_ids)
                
        # Standard classification loss
        base_loss = self.loss_fn(logits, target)
        
        # Apply level-aware weighting to prevent catastrophic forgetting
        level_weights = self.get_level_weights(level_ids, self.current_epoch).to(base_loss.device)
        level_weights = level_weights.unsqueeze(-1)  # (batch, 1) for broadcasting
        
        weighted_loss = base_loss * level_weights
        loss = self.get_masked_loss(weighted_loss, mask, target, None)
        
        # Logging
        self.log('Loss/train', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        
        # Log level weight statistics for monitoring
        self.log('level_weight_mean', level_weights.mean(), on_step=False, on_epoch=True, logger=True)
        if (level_ids == 0).any():
            self.log('level_weight_L0', level_weights[level_ids == 0].mean(), on_step=False, on_epoch=True, logger=True)
        if (level_ids == 1).any():
            self.log('level_weight_L1', level_weights[level_ids == 1].mean(), on_step=False, on_epoch=True, logger=True)
        if (level_ids == 2).any():
            self.log('level_weight_L2', level_weights[level_ids == 2].mean(), on_step=False, on_epoch=True, logger=True)
        
        # Log learning rate
        current_lr = self.optimizers().param_groups[0]['lr']
        self.log('lr', current_lr, on_step=True, on_epoch=False, prog_bar=True, logger=True)

        return loss

    def validation_step(self, batch, batch_idx):
        img, question_token, q_attention_mask, target, token_type_ids_q, info, mask, level_ids = batch

        # Ensure all tensors are on the correct device
        device = img.device  # img should already be on correct device via PL
        if question_token.device != device:
            question_token = question_token.to(device)
        if q_attention_mask.device != device:
            q_attention_mask = q_attention_mask.to(device)
        if token_type_ids_q is not None and token_type_ids_q.device != device:
            token_type_ids_q = token_type_ids_q.to(device)
        if level_ids is not None and level_ids.device != device:
            level_ids = level_ids.to(device)

        if question_token.dim() == 3 and question_token.size(1) == 1:
            question_token = question_token.squeeze(1)
        else:
            question_token = question_token.view(question_token.size(0), -1)

        if q_attention_mask.dim() == 3 and q_attention_mask.size(1) == 1:
            q_attention_mask = q_attention_mask.squeeze(1)
        else:
            q_attention_mask = q_attention_mask.view(q_attention_mask.size(0), -1)

        logits = self(img, question_token, q_attention_mask, token_type_ids_q, level_ids)
        loss = self.loss_fn(logits, target.squeeze(0))
        loss = self.get_masked_loss(loss, mask, target, None)
        self.log('Loss/val', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.args.lr, weight_decay=0.01)
        return optimizer


    def training_epoch_end(self, outputs) -> None:
        preds = predict_autoregressive_VQA(self, self.ar_train_loader_vqa, self.args)
        acc, acc_report, f1, precision, recall, detailed_metrics = self.train_ar_evaluator_vqa.evaluate(preds, self.test_data_train)
        self.logger.experiment.add_scalar('Acc/train', acc, self.current_epoch)
        self.logger.experiment.add_scalar('Acc_Report/train', acc_report, self.current_epoch)
        self.logger.experiment.add_scalar('F1/train', f1,  self.current_epoch)
        self.logger.experiment.add_scalar('precision/train', precision, self.current_epoch)
        self.logger.experiment.add_scalar('recall/train', recall, self.current_epoch)
        print('train/acc_report: ' ,acc_report)
        print('train/detail_metrics: ' ,detailed_metrics)


    def validation_epoch_end(self, outputs) -> None:
        preds = predict_autoregressive_VQA(self, self.ar_val_loader_vqa, self.args)
        acc, acc_report, f1, precision, recall, detailed_metrics = self.val_ar_evaluator_vqa.evaluate(preds, self.test_data_val)
        self.logger.experiment.add_scalar('Acc/val', acc, self.current_epoch)
        self.logger.experiment.add_scalar('Acc_Report/val', acc_report, self.current_epoch)
        self.logger.experiment.add_scalar('F1/val', f1,  self.current_epoch)
        self.logger.experiment.add_scalar('precision/val', precision, self.current_epoch)
        self.logger.experiment.add_scalar('recall/val', recall, self.current_epoch)
        self.log('F1/val', f1, on_step=False, on_epoch=True, prog_bar=True, logger=False)
        print('val/acc_report: ' ,acc_report)
        print('val/detail_metrics: ' ,detailed_metrics)
