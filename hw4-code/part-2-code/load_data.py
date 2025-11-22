import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

from schema_utils import format_enhanced_input, format_enhanced_target

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.data_folder = data_folder
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.data = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        # Load NL queries
        nl_path = os.path.join(data_folder, f"{split}.nl")
        with open(nl_path, 'r') as f:
            nl = [line.strip() for line in f.readlines()]

        data = []
        if split == "test":
            for i, nl_query in enumerate(nl):
                enhanced = format_enhanced_input(nl_query)
                enc_ids = tokenizer.encode(enhanced, return_tensors="pt", truncation=True, max_length=512).squeeze(0)
                data.append({
                    'encoder_input': enc_ids,
                    'nl_query': nl_query,
                    'idx': i
                })
        else:
            sql_path = os.path.join(data_folder, f"{split}.sql")
            with open(sql_path, 'r') as f:
                sql = [line.strip() for line in f.readlines()]
            assert len(nl) == len(sql), "Mismatch between NL and SQL lines"
            for i, (nl_query, sql_query) in enumerate(zip(nl, sql)):
                enhanced = format_enhanced_input(nl_query)
                enc_ids = tokenizer.encode(enhanced, return_tensors="pt", truncation=True, max_length=512).squeeze(0)
                target = format_enhanced_target(sql_query)
                dec_target = tokenizer.encode(target, return_tensors="pt", truncation=True, max_length=512).squeeze(0)
                # BOS token: we use pad token id as a start token for simplicity
                dec_input = torch.cat([torch.tensor([tokenizer.pad_token_id]), dec_target[:-1]])
                data.append({
                    'encoder_input': enc_ids,
                    'decoder_input': dec_input,
                    'decoder_target': dec_target,
                    'nl_query': nl_query,
                    'idx': i
                })
        return data
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_inputs = [item['encoder_input'] for item in batch]
    decoder_inputs = [item['decoder_input'] for item in batch]
    decoder_targets = [item['decoder_target'] for item in batch]

    encoder_ids = pad_sequence(encoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_input_ids = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_target_ids = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = torch.tensor([PAD_IDX] * len(batch)).unsqueeze(1)

    return encoder_ids, encoder_mask, decoder_input_ids, decoder_target_ids, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_inputs = [item['encoder_input'] for item in batch]
    encoder_ids = pad_sequence(encoder_inputs, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = torch.tensor([PAD_IDX] * len(batch)).unsqueeze(1)
    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # Use preprocessed training data if available, otherwise fall back to original
    train_nl_file = os.path.join(data_folder, 'train_preprocessed.nl')
    train_sql_file = os.path.join(data_folder, 'train_preprocessed.sql')
    if os.path.exists(train_nl_file) and os.path.exists(train_sql_file):
        train_x = load_lines(train_nl_file)
        train_y = load_lines(train_sql_file)
    else:
        train_x = load_lines(os.path.join(data_folder, 'train.nl'))
        train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x