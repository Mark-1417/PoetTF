import json
import os
import random
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from config import Config
from main import PoetryModel2, Trainer, get_data, set_logger, set_seed


def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def save_json(path, data):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def split_train_test(data, train_ratio=0.8, seed=123):
    items = data.copy()
    random.Random(seed).shuffle(items)
    total = len(items)
    split_index = int(total * train_ratio)
    return items[:split_index], items[split_index:]


def serializable_config(config):
    result = {}
    for key, value in vars(config).items():
        if key.startswith('_'):
            continue
        if isinstance(value, torch.device):
            result[key] = str(value)
        elif isinstance(value, (str, int, float, bool, list, dict, type(None))):
            result[key] = value
    return result


def main():
    config = Config()
    config.do_train = True
    config.do_test = True
    config.do_predict = True
    config.do_load_model = False
    config.seed = 123
    config.data_path = './data/peot.txt'

    run_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join('runs', f'baseline_{run_name}')
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, 'checkpoints'))
    ensure_dir(os.path.join(run_dir, 'logs'))
    ensure_dir(os.path.join(run_dir, 'results'))
    ensure_dir(os.path.join(run_dir, 'cache'))

    config.log_path = os.path.join(run_dir, 'logs', 'train.log')
    config.save_path = os.path.join(run_dir, 'checkpoints', 'best.pt')
    config.load_path = os.path.join(run_dir, 'checkpoints', 'best.pt')
    config.metrics_path = os.path.join(run_dir, 'results', 'metrics.json')
    config.samples_path = os.path.join(run_dir, 'results', 'samples.json')
    config.config_snapshot_path = os.path.join(run_dir, 'results', 'config.json')
    config.pickle_path = os.path.join(run_dir, 'cache', 'peot.npz')
    config.run_dir = run_dir

    set_seed(config.seed)
    set_logger(config.log_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.device = device

    data, word2idx, idx2word = get_data(config)
    config.word2idx = word2idx
    config.idx2word = idx2word

    train_data, test_data = split_train_test(data, seed=config.seed)
    train_tensor = torch.from_numpy(train_data)
    test_tensor = torch.from_numpy(test_data)

    train_loader = DataLoader(train_tensor, batch_size=config.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_tensor, batch_size=config.batch_size, shuffle=False, num_workers=2)

    model = PoetryModel2(len(word2idx), config.embedding_dim, config.hidden_dim)
    model.to(device)

    import main as main_module
    main_module.model = model

    trainer = Trainer(model, config)
    train_result = trainer.train(train_loader, test_loader)

    if os.path.exists(config.save_path):
        model.load_state_dict(torch.load(config.save_path, map_location=device))

    normal = trainer.generate('丽日照残春')
    acrostic = trainer.gen_acrostic('深度学习')

    metrics = {
        'config': serializable_config(config),
        'data': {
            'total_samples': int(len(data)),
            'train_samples': int(len(train_data)),
            'test_samples': int(len(test_data)),
            'vocab_size': int(len(word2idx)),
        },
        'train': train_result,
        'samples': {
            'normal_prompt': '丽日照残春',
            'normal': ''.join(normal),
            'acrostic_prompt': '深度学习',
            'acrostic': ''.join(acrostic),
        },
    }

    save_json(config.metrics_path, metrics)
    save_json(config.samples_path, metrics['samples'])
    save_json(config.config_snapshot_path, serializable_config(config))

    print('run_dir:', run_dir)
    print('saved:', config.metrics_path)
    print('normal:', ''.join(normal))
    print('acrostic:', ''.join(acrostic))


if __name__ == '__main__':
    main()
