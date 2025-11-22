import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example, idx):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    # Use a per-example deterministic RNG for reproducible transforms across runs
    local_rng = random.Random(12345 + int(idx))

    text = example["text"]
    tokens = word_tokenize(text)
    detok = TreebankWordDetokenizer()

    # Transformation strengths (tuned to induce a >4pt drop)
    replace_prob = 0.6   # synonym replacement probability
    typo_prob    = 0.12  # gentle typo probability
    drop_prob    = 0.10  # probability to drop a content token entirely

    # Common function words to avoid replacing
    stop_like = {
        'the','a','an','and','or','but','in','on','at','to','for','of','with','by',
        'is','are','was','were','be','been','being','have','has','had','do','does','did',
        'will','would','could','should','may','might','can','must','this','that','these','those'
    }

    # Nearby keys map (very small) for gentle typos on vowels
    nearby = {
        'a':'qs', 'e':'wr', 'i':'uo', 'o':'ip', 'u':'yi'
    }

    new_tokens = []
    for tok in tokens:
        # Keep punctuation/numbers as is
        if not tok.isalpha():
            new_tokens.append(tok)
            continue

        lower_tok = tok.lower()

        # Small chance to inject a gentle typo
        if len(lower_tok) > 3 and local_rng.random() < typo_prob:
            chars = list(lower_tok)
            for idx, ch in enumerate(chars):
                if ch in nearby and local_rng.random() < 0.2:
                    choices = nearby[ch]
                    chars[idx] = local_rng.choice(choices)
                    break
            typo_word = "".join(chars)
            # Preserve case
            if tok.istitle():
                typo_word = typo_word.capitalize()
            elif tok.isupper():
                typo_word = typo_word.upper()
            new_tokens.append(typo_word)
            continue

        # Optional content-word drop (acts like mild deletion noise)
        if (lower_tok not in stop_like) and (len(lower_tok) >= 3) and (local_rng.random() < drop_prob):
            # skip adding this token
            continue

        # Synonym replacement (aggressive)
        if (lower_tok not in stop_like) and (len(lower_tok) >= 3) and (local_rng.random() < replace_prob):
            cand = set()
            for syn in wordnet.synsets(lower_tok):
                for lemma in syn.lemmas():
                    w = lemma.name().replace('_', ' ')
                    if w.isalpha() and w.lower() != lower_tok and len(w) >= 3:
                        cand.add(w)
            if cand:
                rep = local_rng.choice(list(cand))
                if tok.istitle():
                    rep = rep.capitalize()
                elif tok.isupper():
                    rep = rep.upper()
                new_tokens.append(rep)
                continue

        # Fallback to original token
        new_tokens.append(tok)

    example["text"] = detok.detokenize(new_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
