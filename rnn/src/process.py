import json
import os
import numpy as np


def pad_sequences(sequences, maxlen=None, padding='pre', truncating='pre', value=0):
    lengths = [len(seq) for seq in sequences]
    if maxlen is None:
        maxlen = max(lengths)
    result = np.full((len(sequences), maxlen), value, dtype='int64')
    for index, seq in enumerate(sequences):
        if truncating == 'pre':
            trunc = seq[-maxlen:]
        else:
            trunc = seq[:maxlen]
        trunc = np.asarray(trunc, dtype='int64')
        if padding == 'post':
            result[index, :len(trunc)] = trunc
        else:
            result[index, -len(trunc):] = trunc
    return result


def _load_texts(data_path):
    texts = []
    suffix = os.path.splitext(data_path)[1].lower()
    with open(data_path, 'r', encoding='utf-8-sig') as fp:
        if suffix == '.jsonl':
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = item.get('content') or item.get('poem') or item.get('generated') or ''
                text = str(text).strip()
                if text:
                    texts.append(text)
        elif suffix == '.json':
            value = json.load(fp)
            if isinstance(value, list):
                for item in value:
                    text = item.get('content') or item.get('poem') or item.get('generated') or ''
                    text = str(text).strip()
                    if text:
                        texts.append(text)
            else:
                text = value.get('content') or value.get('poem') or value.get('generated') or ''
                text = str(text).strip()
                if text:
                    texts.append(text)
        else:
            texts = [line.strip() for line in fp if line.strip()]
    return texts


def get_data(config):
    if os.path.exists(config.pickle_path):
        cached = np.load(config.pickle_path, allow_pickle=True)
        data = cached['data']
        word2idx = cached['word2idx'].item()
        idx2word = cached['idx2word'].item()
        return data, word2idx, idx2word

    lines = _load_texts(config.data_path)
    words = {word for sentence in lines for word in sentence}
    word2idx = {_word: _ix + 4 for _ix, _word in enumerate(words)}
    word2idx['PAD'] = 0
    word2idx['UNK'] = 1
    word2idx['SOP'] = 2
    word2idx['EOP'] = 3
    idx2word = {_ix: _word for _word, _ix in word2idx.items()}

    sequences = []
    for sentence in lines:
        chars = ['SOP'] + list(sentence) + ['EOP']
        sequences.append([word2idx.get(char, word2idx['UNK']) for char in chars])

    pad_data = pad_sequences(sequences, maxlen=config.max_len, padding='post', truncating='post', value=0)
    np.savez_compressed(config.pickle_path, data=pad_data, word2idx=word2idx, idx2word=idx2word)
    return pad_data, word2idx, idx2word
