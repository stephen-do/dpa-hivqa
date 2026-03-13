import argparse
import json
import os
import warnings
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import pytorch_lightning as pl
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader
from torchvision import transforms
from torchinfo import summary
from data_utils import custom_collate
from data_utils.data_radrestruct import RadReStruct
from models.wrapper import ModelWrapper

warnings.simplefilter("ignore", UserWarning)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Finetune on RadReStruct")

    parser.add_argument('--run_name', type=str, required=False, default="debug", help="run name for wandb")
    parser.add_argument('--data_dir', type=str, required=False, default="data/radrestruct", help="path for data")

    parser.add_argument('--model_dir', type=str, required=False, default="", help="path to load weights")
    parser.add_argument('--save_dir', type=str, required=False, default="checkpoints_radrestruct", help="path to save weights")
    parser.add_argument('--use_pretrained', action='store_true', default=False, help="use pretrained weights or not")
    parser.add_argument('--mixed_precision', action='store_true', default=True, help="use mixed precision or not")

    parser.add_argument('--progressive', action='store_true', default=True, help="use progressive answering of questions")
    parser.add_argument('--match_instances', action='store_true', default=True, help="do optimal instance matching")
    parser.add_argument('--aug_history', action='store_true', default=True, help="do history augmentation")
    parser.add_argument('--use_level_heads', action='store_true', default=True, help="use separate classifier heads for each hierarchy level to prevent catastrophic forgetting")

    # Training hyperparameters
    parser.add_argument('--seed', type=int, required=False, default=42, help="set seed for reproducibility")
    parser.add_argument('--num_workers', type=int, required=False, default=12, help="number of workers")
    parser.add_argument('--epochs', type=int, required=False, default=50, help="num epochs to train")
    parser.add_argument('--classifier_dropout', type=float, required=False, default=0.2, help="dropout for classifier")
    parser.add_argument('--hidden_dropout_prob', type=float, required=False, default=0.1, help="hidden dropout probability")

    parser.add_argument('--max_position_embeddings', type=int, required=False, default=512, help="max length of sequence")
    parser.add_argument('--batch_size', type=int, required=False, default=32, help="batch size")
    parser.add_argument('--lr', type=float, required=False, default=1e-5, help="learning rate")
    
    parser.add_argument('--acc_grad_batches', type=int, required=False, default=2, help="how many batches to accumulate gradients")
    parser.add_argument('--image_res', type=int, required=False, default=448, help="image resolution (BioViL-T uses 448x448 crop after 512 resize)")
    parser.add_argument('--resize_size', type=int, required=False, default=512, help="resize size before crop (BioViL-T uses 512)")
    parser.add_argument('--num_classes', type=int, required=False, default=96, help="number of answer classes")
    parser.add_argument('--level_weight_strategy', type=str, required=False, default='tuyen', 
                        choices=['balanced', 'curriculum', 'focal', 'retention'],
                        help="strategy for level-aware loss weighting to prevent catastrophic forgetting")
    parser.add_argument('--model', type=str, required=False, default='global', choices=['dual', 'global', 'patch', 'my', 'gate'], help="model type to use")
    
    args = parser.parse_args()

    args.num_question_tokens = args.max_position_embeddings - 3

    # create directory for saving params
    if not os.path.exists(f'{args.save_dir}/{args.run_name}'):
        os.makedirs(f'{args.save_dir}/{args.run_name}')
    with open(os.path.join(args.save_dir, f'{args.run_name}/commandline_args.txt'), 'w+') as f:
        json.dump(args.__dict__, f, indent=2)

    pl.seed_everything(args.seed, workers=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Initialize model with Hi-ML-Multimodal pretrained encoders
    model = ModelWrapper(args)

    summary(model)
    # checkpoint_path = '/hdd_data01/tuyendn3/thesis/rad-restruct/checkpoints_radrestruct/my_balance_freeze/epoch=23-F1/val=0.48.ckpt'
    # print(f"Loading checkpoint from {checkpoint_path}")
    # missing_keys, unexpected_keys = model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device('cpu'))['state_dict'])
    # assert len(missing_keys) == 0
    # assert len(unexpected_keys) == 0

    # Load checkpoint if specified
    if args.use_pretrained and args.model_dir:
        print(f"Loading checkpoint from {args.model_dir}")
        checkpoint = torch.load(args.model_dir, map_location=torch.device('cpu'))
        
        # Load state dict - image encoder is frozen so those weights won't be updated
        state_dict = checkpoint['state_dict']
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"Warning: Missing keys when loading checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys when loading checkpoint: {unexpected_keys}")

    norm_tfm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tfm = transforms.Compose([
        transforms.Resize((args.resize_size, args.resize_size)),  # Resize short edge to 512 (BioViL-T standard)
        transforms.CenterCrop(args.image_res),  # CenterCrop to 448x448 (BioViL-T standard)
        transforms.RandomHorizontalFlip(p=0.5),  # Random horizontal flip
        transforms.RandomRotation(degrees=10),  # Small random rotation
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),  # Color augmentation
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # Small translation
        transforms.ToTensor(),
        norm_tfm
    ])
    test_tfm = transforms.Compose([
        transforms.Resize((args.resize_size, args.resize_size)),  # Resize short edge to 512
        transforms.CenterCrop(args.image_res),  # CenterCrop to 448x448
        transforms.ToTensor(),
        norm_tfm
    ])

    traindataset = RadReStruct(tfm=train_tfm, mode='train', args=args)
    valdataset = RadReStruct(tfm=test_tfm, mode='val', args=args)

    trainloader = DataLoader(traindataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=custom_collate, pin_memory=True)
    valloader = DataLoader(valdataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=custom_collate, pin_memory=True)

    logger = pl.loggers.TensorBoardLogger('runs2', name=args.run_name)

    checkpoint_callback = ModelCheckpoint(monitor='F1/val', dirpath=os.path.join(args.save_dir, args.run_name), filename='{epoch}-{F1/val:.2f}',
                                          mode='max', every_n_epochs=1, save_last=True, save_top_k=10)

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=1 if torch.cuda.is_available() else None,
        max_epochs=args.epochs,
        precision=16 if args.mixed_precision and torch.cuda.is_available() else 32,
        num_sanity_val_steps=0,
        accumulate_grad_batches=args.acc_grad_batches,
        logger=logger,
        callbacks=[checkpoint_callback],
        benchmark=False,
        deterministic=True
    )

    if args.use_pretrained:
        trainer.fit(model, train_dataloaders=trainloader, val_dataloaders=valloader, ckpt_path=args.model_dir)
    else:
        trainer.fit(model, train_dataloaders=trainloader, val_dataloaders=valloader)

