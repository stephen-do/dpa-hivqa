import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pydash import at
from torch.utils.data import Dataset
from transformers import AutoTokenizer, BertTokenizer


def determine_question_level(info):
    """
    Determine hierarchy level from question info dict based on path structure.
    d
    Hierarchy levels (based on radiology report structure):
        Level 1 (Low granularity - Existence checks): 
            - "Are there any signs/diseases in [area]?"
            - Pattern: area_topic (depth 2)
            - Examples: "lung_signs", "cardiovascular system_diseases", "foreign objects_objects"
        
        Level 2 (Medium granularity - Element identification):
            - "Is there [specific finding]?" or "Is there anything abnormal in [region]?"
            - Pattern: area_topic_element (depth 3)
            - Examples: "lung_signs_opacity", "lung_body_regions", "pleura_diseases_pleural effusion"
        
        Level 3 (High granularity - Attribute details):
            - "What is the [attribute]?" (localization, degree, size, etc.)
            - Pattern: area_topic_element_attribute (depth 4+)
            - Examples: "lung_signs_opacity_degree", "pleura_diseases_pleural effusion_body_region"
    
    Args:
        info: dict with 'path' key following the structure: area_topic[_element[_attribute]]
    
    Returns:
        level: int in [0, 1, 2] corresponding to levels [1, 2, 3]
    """
    if 'path' not in info:
        # Default to level 2 (medium granularity) if no path info
        return 1
    
    path = info['path']
    path_parts = path.split('_')
    depth = len(path_parts)
    
    # Level 1: Depth 2 - Area and topic only (existence checks)
    # Examples: "lung_signs", "cardiovascular system_diseases", "foreign objects_objects"
    if depth == 2:
        return 0  # Level 1
    
    # Level 2: Depth 3 - Element identification
    # Examples: "lung_signs_opacity", "lung_body_regions", "pleura_diseases_pleural effusion"
    elif depth == 3 and 'body_regions' in path:
        return 0  # Level 1
    
    elif depth == 3:
        return 1  # Level 2 - Medium granularity

    elif depth == 4 and 'body_regions' in path:
        return 1  # Level 2 - Medium granularity
    
    # Level 3: Depth 4+ - Attribute details
    # Examples: "lung_signs_opacity_degree", "lung_signs_opacity_body_region"
    else:  # depth >= 4
        return 2  # Level 3 - High granularity


def encode_text_progressive(question, history, tokenizer, mode, args, level_id):
    # Augmentation for training: random dropping and shuffling of history
    if mode == "train" and args.aug_history:
        if len(history) > 0:
            keep_num = int(torch.randint(0, len(history) + 1, (1,)))  # drops between 0 and len(history) elements
            # randomly sample keep_num elements from history
            keep_idxs = random.sample(range(len(history)), keep_num)
            # always keep level 2 question as it shows the current position in the report
            if len(history) > 1 and 1 not in keep_idxs:
                keep_idxs.append(1)

            keep_idxs = sorted(keep_idxs)
            history = [history[i] for i in keep_idxs]

            # randomly shuffle level 3 questions
            if len(history) > 2:
                # find idx of question id 1 in keep_idxs
                lvl2_idx = keep_idxs.index(1)

                # shuffle all after lvl2_idx
                copy = history[lvl2_idx + 1:]
                random.shuffle(copy)
                history[lvl2_idx + 1:] = copy

    # Encode current question (Segment A - highest priority)
    encoded_question = tokenizer.encode(question)[1:-1]  # Remove [CLS] and [SEP]
    
    # Encode history (Segment B)
    encoded_history = []
    if args.progressive:  # else leave history empty
        for elem in history:
            q_tokens = tokenizer.encode(elem[0])[1:-1]
            a_tokens = tokenizer.encode(', '.join(elem[1]))[1:-1]  # list of all answers to the question
            # Format: <question> [SEP] <answer> [SEP]
            encoded_history.extend(q_tokens + [tokenizer.sep_token_id] + a_tokens + [tokenizer.sep_token_id])
    
    # Smart truncation: ensure current question always fits
    max_history_len = args.num_question_tokens - len(encoded_question)
    if len(encoded_history) > max_history_len:
        # Keep the MOST RECENT history (truncate from beginning)
        # This ensures we preserve the most relevant context
        encoded_history = encoded_history[-max_history_len:]
        if len(encoded_history) > 0:
            print(f"Truncating history: question='{question[:50]}...', history_len={len(encoded_history)}")

    # Build standard BERT two-segment format:
    # [CLS] <current_question> [SEP] <history> [SEP]
    # Segment A (token_type_id=0): current question
    # Segment B (token_type_id=1): history
    tokens = [tokenizer.cls_token_id] + encoded_question + [tokenizer.sep_token_id] + encoded_history + [tokenizer.sep_token_id]
    # Token type IDs: 0 for segment A, 1 for segment B
    # [CLS]=0, <question>=0, [SEP]=0, <history>=1, [SEP]=1
    token_type_ids = [0] + [0] * len(encoded_question) + [0] + [1] * len(encoded_history) + [1]
    
    # Attention mask and padding
    q_attn_mask = [1] * len(tokens)
    n_pad = args.max_position_embeddings - len(tokens)
    tokens.extend([0] * n_pad)
    q_attn_mask.extend([0] * n_pad)
    token_type_ids.extend([0] * n_pad)  # Padding uses token_type_id=0

    assert len(tokens) == args.max_position_embeddings
    assert len(q_attn_mask) == args.max_position_embeddings
    assert len(token_type_ids) == args.max_position_embeddings

    return tokens, q_attn_mask, torch.tensor(token_type_ids, dtype=torch.long)

def encode_answer(answer, answer_options):
    # convert to multi-hot encoding
    answer_labels = [0] * len(answer_options)
    for ans in answer:
        answer_labels[answer_options[ans]] = 1

    return answer_labels


def calculate_bin_weights(samples, answer_options):
    class_occurences = [0] * len(answer_options)
    for sample in samples:
        for option in sample[0][3]["options"]:
            class_occurences[answer_options[option]] += 1

    vector_answers = np.array([encode_answer(sample[0][1], answer_options) for sample in samples])
    pos_occurrences = np.sum(vector_answers, axis=0)
    pos_weights = np.divide(class_occurences, pos_occurrences)

    # save class weights
    with open('data/radrestruct/all_pos_weights.json', 'w') as f:
        json.dump(pos_weights.tolist(), f)
    return pos_weights


def get_targets_for_split(split, limit_data=None):
    with open("data/radrestruct/id_to_img_mapping_frontal_reports.json", "r") as f:
        id_to_img_mapping = json.load(f)
    reports = sorted(os.listdir(f'data/radrestruct/{split}_vectorized_answers'))
    if limit_data is not None:
        reports = reports[:limit_data]  # for evaluation during training

    targets = []
    for report in reports:
        with open(f'data/radrestruct/{split}_vectorized_answers/{report}', 'r') as f:
            report_dict = json.load(f)

        report_vector = list(report_dict.values())
        for _ in id_to_img_mapping[report.split('.')[0]]:  # some reports are appended multiple times as they correspond to multiple images
            targets.append(report_vector)

    targets = np.array(targets, dtype=float)
    return targets


class RadReStruct(Dataset):
    """
    dataset for question-level training and inference: each element consists of the image and one corresponding question with history

        returns:
            img: transformed image tensor
            tokens: tokenized question + history
            q_attn_mask: attention mask for question + history
            answer: multi-hot encoding of label vector
            token_type_ids: token type ids for question + history
            info: dict with additional information about the question (single or multiple choice, options)
            mask: label mask for loss calculation (which answer options are valid for this question)
    """

    def __init__(self, tfm=None, mode='train', args=None):

        self.tfm = tfm
        self.args = args

        # Use CXR-BERT tokenizer from hi-ml-multimodal
        # Try to load BioViL-T tokenizer, fallback to bert-base-uncased
        try:
            from health_multimodal.text.utils import get_biovil_t_bert
            # BioViL-T tokenizer from Hugging Face
            self.tokenizer, _  = get_biovil_t_bert()
            print("Loaded CXRBertTokenizer Specialized from hi-ml-multimodal")
        except:
            # Fallback to args.bert_model or default
            self.tokenizer = AutoTokenizer.from_pretrained(
                getattr(args, 'bert_model', 'bert-base-uncased'), 
                trust_remote_code=True
            )

        # get file names of data in radrestruct/{split}_qa_pairs
        with open("data/radrestruct/id_to_img_mapping_frontal_reports.json", "r") as f:
            self.id_to_img_mapping = json.load(f)

        self.reports = sorted(os.listdir(f'data/radrestruct/{mode}_qa_pairs'))
        # all images corresponding to reports in radrestruct/{split}_qa_pairs
        self.images = []
        for report in self.reports:
            for elem in self.id_to_img_mapping[report.split('.')[0]]:
                self.images.append((report, elem))

        # get all question - image pairs
        self.samples = []
        for report, img in self.images:
            report_id = report.split('.')[0]
            with open(f'data/radrestruct/{mode}_qa_pairs/{report}', 'r') as f:
                qa_pairs = json.load(f)

            for qa_pair_idx, qa_pair in enumerate(qa_pairs):
                sample_id = f"{img}_{report_id}_{qa_pair_idx}"
                self.samples.append((qa_pair, img, sample_id))

        self.mode = mode

        with open('data/radrestruct/answer_options.json', 'r') as f:
            self.answer_options = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        qa_sample, img_name, sample_id = self.samples[idx]

        img_path = Path('data/radrestruct/images') / f'{img_name}.png'
        img = Image.open(img_path)
        if self.tfm:
            img = self.tfm(img)

        question = qa_sample[0]
        answer = qa_sample[1]
        history = qa_sample[2]
        info = qa_sample[3]

        # create loss mask
        options = info['options']
        answer_idxs = at(self.answer_options, *options)
        # create mask of size (batch_size, num_options) where 1 means that the option idx is in answer_idxs for this batch element
        mask = torch.zeros((len(self.answer_options)), dtype=torch.bool)
        mask[answer_idxs] = 1
        answer = encode_answer(answer, self.answer_options)
        # Determine hierarchy level from path
        level_id = determine_question_level(info)

        tokens, q_attn_mask, token_type_ids = encode_text_progressive(question, history, self.tokenizer, mode=self.mode, args=self.args, level_id=level_id)

        # Sanity check: ensure tokens fall within tokenizer vocab to avoid Embedding index errors later.
        max_token_id = max(tokens) if len(tokens) > 0 else 0
        try:
            tokenizer_vocab_size = len(self.tokenizer)
        except Exception:
            tokenizer_vocab_size = getattr(self.tokenizer, 'vocab_size', None)

        if tokenizer_vocab_size is not None and max_token_id >= tokenizer_vocab_size:
            raise IndexError(
                f"Token id {max_token_id} >= tokenizer vocab size {tokenizer_vocab_size}. "
                "This usually means the tokenizer used to build the model and the tokenizer used for data differ. "
                "Ensure `args.bert_model` is consistent and that tokenization/truncation logic matches."
            )

        return img, torch.tensor(tokens, dtype=torch.long), torch.tensor(q_attn_mask, dtype=torch.long), \
               torch.tensor(answer, dtype=torch.float), token_type_ids, info, mask, torch.tensor(level_id, dtype=torch.long)

class RadReStructEval(Dataset):
    """dataset for report-level inference

        returns:
            img: transformed image tensor
            report: report dict in format of report jsons including labels
            report_vector_gt: ground truth in vectorized form (multi-hot encoding of all selected answers of length 2470)
    """

    def __init__(self, tfm=None, mode='val', args=None, limit_data=None):

        self.tfm = tfm
        self.args = args

        # Use CXR-BERT tokenizer from hi-ml-multimodal
        try:
            from health_multimodal.text.utils import get_biovil_t_bert
            # BioViL-T tokenizer from Hugging Face
            self.tokenizer, _  = get_biovil_t_bert()
            print("Loaded CXRBertTokenizer Specialized from hi-ml-multimodal")
        except:
            self.tokenizer = AutoTokenizer.from_pretrained(
                getattr(args, 'bert_model', 'bert-base-uncased'), 
                trust_remote_code=True
            )

        # get file names of data in radrestruct/{split}_qa_pairs
        with open("data/radrestruct/id_to_img_mapping_frontal_reports.json", "r") as f:
            self.id_to_img_mapping = json.load(f)

        self.reports = sorted(os.listdir(f'data/radrestruct/{mode}_qa_pairs'))
        if limit_data is not None:
            self.reports = self.reports[:limit_data]  # for evaluation during training

        # all images corresponding to reports in radrestruct/{split}_qa_pairs
        self.samples = []
        for report_name in self.reports:
            # load report
            with open(f'data/radrestruct/new_reports/{report_name}', 'r') as f:
                report = json.load(f)

            # load target
            with open(f'data/radrestruct/{mode}_vectorized_answers/{report_name}', 'r') as f:
                report_dict = json.load(f)
            report_vector_gt = list(report_dict.values())

            report = {report_name.split('.')[0]: report}
            for elem in self.id_to_img_mapping[report_name.split('.')[0]]:
                self.samples.append((report, elem, report_vector_gt))

        self.mode = mode
        with open('data/radrestruct/answer_options.json', 'r') as f:
            self.answer_options = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        report, img_name, report_vector_gt = self.samples[idx]
        img_path = Path('data/radrestruct/images') / f'{img_name}.png'
        img = Image.open(img_path)
        if self.tfm:
            img = self.tfm(img)

        return img, report, torch.tensor(report_vector_gt, dtype=torch.long)
