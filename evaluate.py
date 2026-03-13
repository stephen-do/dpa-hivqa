import argparse
import json
import os
import warnings
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchinfo import summary
from data_utils import custom_collate
from data_utils.data_radrestruct import RadReStructEval, get_targets_for_split
from evaluation.evaluator_radrestruct import AutoregressiveEvaluator
from models.wrapper import ModelWrapper
from evaluation.predict_autoregressive import predict_autoregressive_VQA

warnings.simplefilter("ignore", UserWarning)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Finetune on RadReStruct")

    parser.add_argument('--run_name', type=str, required=False, default="debug", help="run name for wandb")
    parser.add_argument('--data_dir', type=str, required=False, default="data/radrestruct", help="path for data")
    parser.add_argument('--model_dir', type=str, required=False, default="/hdd_data01/tuyendn3/thesis/rad-restruct/checkpoints_radrestruct/patch_balance_freeze/epoch=26-F1/val=0.49.ckpt", help="path to load weights")
    parser.add_argument('--save_dir', type=str, required=False, default="checkpoints_radrestruct", help="path to save weights")
    parser.add_argument('--use_pretrained', action='store_true', default=True, help="use pretrained weights or not")
    parser.add_argument('--mixed_precision', action='store_true', default=True, help="use mixed precision or not")

    parser.add_argument('--bert_model', type=str, required=False, default="microsoft/BiomedVLP-BioViL-T", help="pretrained question encoder (CXR-BERT tokenizer)")

    parser.add_argument('--progressive', action='store_true', default=True, help="use progressive answering of questions")
    parser.add_argument('--match_instances', action='store_true', default=True, help="do optimal instance matching")
    parser.add_argument('--aug_history', action='store_true', default=True, help="do history augmentation")
    
    parser.add_argument('--seed', type=int, required=False, default=42, help="set seed for reproducibility")
    parser.add_argument('--num_workers', type=int, required=False, default=4, help="number of workers")

    parser.add_argument('--batch_size', type=int, required=False, default=1, help="batch size")
    parser.add_argument('--max_position_embeddings', type=int, required=False, default=512, help="max length of sequence")
    
    parser.add_argument('--acc_grad_batches', type=int, required=False, default=2, help="how many batches to accumulate gradients")
    parser.add_argument('--image_res', type=int, required=False, default=448, help="image resolution (BioViL-T uses 448x448 crop after 512 resize)")
    parser.add_argument('--resize_size', type=int, required=False, default=512, help="resize size before crop (BioViL-T uses 512)")
    parser.add_argument('--num_classes', type=int, required=False, default=96, help="number of answer classes") 

    parser.add_argument('--use_patch_fusion', action='store_true', default=True, help="use patch fusion or not")
    parser.add_argument('--patch_pooling', type=str, required=False, default='mean', choices=['mean', 'max', 'attention'], help="patch pooling method")
    parser.add_argument('--use_only_patches', action='store_true', default=True, help="use ONLY patch features (remove global features completely)")

    parser.add_argument('--use_bidirectional_fusion', action='store_true', default=True, help="use patch fusion or not")
    parser.add_argument('--fusion_method', type=str, required=False, default='add', choices=['add', 'concat', 'gate'], help="fusion method for bidirectional fusion")
    parser.add_argument('--num_fusion_layers', type=int, required=False, default=2, help="number of stacked fusion layers (depth)")
    parser.add_argument('--model', type=str, required=False, default='patch', choices=['dual', 'global', 'patch'], help="model type to use")
 


    args = parser.parse_args()

    # Calculate num_question_tokens for text tokenization
    # BioViL-T uses global pooled image features (128-dim), NOT patch tokens, so no num_image_tokens needed
    # Token structure: [CLS] + [SEP] + encoded_history + [SEP] = 3 special tokens
    # max_position_embeddings = 512 (CXR-BERT standard from HuggingFace BertConfig)
    # CRITICAL FIX: 196 is number of image patches, NOT related to text sequence length
    args.num_question_tokens = args.max_position_embeddings - 3  # 509 tokens for question+history

    # create directory for saving params
    if not os.path.exists(f'{args.save_dir}/{args.run_name}'):
        os.makedirs(f'{args.save_dir}/{args.run_name}')
    with open(os.path.join(args.save_dir, f'{args.run_name}/commandline_args.txt'), 'w+') as f:
        json.dump(args.__dict__, f, indent=2)

    pl.seed_everything(args.seed, workers=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Using standard architecture")
    model = ModelWrapper(args)    

    summary(model)
    model.to(device)

    if args.use_pretrained:
        print(f"Loading checkpoint from {args.model_dir}")
        missing_keys, unexpected_keys = model.load_state_dict(torch.load(args.model_dir, map_location=torch.device('cpu'))['state_dict'], strict=False)
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
        assert len(missing_keys) == 0
        assert len(unexpected_keys) == 0

    norm_tfm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    test_tfm = transforms.Compose([
        transforms.Resize((args.resize_size, args.resize_size)),  # Resize short edge to 512
        transforms.CenterCrop(args.image_res),  # CenterCrop to 448x448
        transforms.ToTensor(),
        norm_tfm
    ])
    valdataset = RadReStructEval(tfm=test_tfm, mode='test', args=args)

    valloader = DataLoader(valdataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=custom_collate)

    preds = predict_autoregressive_VQA(model, valloader, args)

    evaluator = AutoregressiveEvaluator()
    

    targets = get_targets_for_split('test')

    acc, acc_report, f1, precision, recall, detailed_metrics = evaluator.evaluate(preds, targets[:len(preds)])
    print(f"Acc: {acc}, Report_acc: {acc_report}, F1: {f1}, Prec: {precision}, Rec: {recall}")
    print(detailed_metrics)
    print("Done")
