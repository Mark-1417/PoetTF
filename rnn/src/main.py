import argparse
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config
from model import PoetryModel2
from process import get_data
from utils import set_logger, set_seed

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'all.jsonl'
DEFAULT_RUNS_DIR = ROOT_DIR / 'runs' / 'rnn'


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    ensure_dir(Path(path).parent)
    with open(path, 'w', encoding='utf-8') as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def split_train_test(data, train_ratio=0.8, shuffle=True, seed=123):
    items = data.copy()
    if shuffle:
        random.Random(seed).shuffle(items)
    total = len(items)
    train_total = int(total * train_ratio)
    train_data = items[:train_total]
    test_data = items[train_total:]
    print(f'总共有数据{total}条')
    print(f'划分后，训练集{train_total}条')
    print(f'划分后，测试集{total - train_total}条')
    return train_data, test_data


class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.criterion = nn.CrossEntropyLoss()

    def train(self, train_loader, test_loader=None):
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.lr)
        global_step = 0
        best_test_loss = float('inf')
        best_epoch = None
        total_step = len(train_loader) * self.config.num_epoch
        history = []
        for epoch in range(1, self.config.num_epoch + 1):
            total_loss = 0.0
            for train_step, train_data in enumerate(train_loader):
                self.model.train()
                train_data = train_data.long().to(self.config.device)
                input_ids = train_data[:, :-1]
                target = train_data[:, 1:]
                output, _ = self.model(input_ids)
                active = (input_ids > 0).view(-1)
                active_output = output[active]
                active_target = target.contiguous().view(-1)[active]
                loss = self.criterion(active_output, active_target)
                total_loss += loss.item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                logger.info('epoch:%s step:%s/%s loss:%s', epoch, global_step, total_step, loss.item())
                global_step += 1
            epoch_record = {
                'epoch': epoch,
                'train_loss': total_loss / max(len(train_loader), 1),
            }
            logger.info('epoch:%s total_loss:%s', epoch, total_loss)
            if self.config.do_test and test_loader is not None:
                test_loss = self.test(test_loader)
                epoch_record['test_loss'] = test_loss
                if test_loss < best_test_loss:
                    torch.save(self.model.state_dict(), self.config.save_path)
                    best_test_loss = test_loss
                    best_epoch = epoch
                logger.info('epoch:%s test_loss:%s', epoch, test_loss)
            history.append(epoch_record)
        logger.info('====================')
        logger.info('在第%s个epoch损失最小为：%s', best_epoch, best_test_loss)
        return {'history': history, 'best_epoch': best_epoch, 'best_test_loss': best_test_loss}

    def test(self, test_loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for test_data in test_loader:
                test_data = test_data.long().to(self.config.device)
                input_ids = test_data[:, :-1]
                target = test_data[:, 1:]
                output, _ = self.model(input_ids)
                active = (input_ids > 0).view(-1)
                active_output = output[active]
                active_target = target.contiguous().view(-1)[active]
                loss = self.criterion(active_output, active_target)
                total_loss += loss.item()
        return total_loss / max(len(test_loader), 1)

    def generate(self, start_words, prefix_words=None):
        results = list(start_words)
        start_word_len = len(start_words)
        input_ids = torch.tensor([self.config.word2idx['SOP']]).view(1, 1).long().to(self.config.device)
        hidden = None
        if prefix_words:
            for word in prefix_words:
                _, hidden = self.model(input_ids, hidden)
                input_ids = input_ids.data.new([self.config.word2idx.get(word, self.config.word2idx['UNK'])]).view(1, 1)
        for i in range(self.config.max_gen_len):
            output, hidden = self.model(input_ids, hidden)
            if i < start_word_len:
                word = results[i]
                input_ids = input_ids.data.new([self.config.word2idx.get(word, self.config.word2idx['UNK'])]).view(1, 1)
            else:
                top_index = output.data[0].topk(1)[1][0].item()
                word = self.config.idx2word[top_index]
                results.append(word)
                input_ids = input_ids.data.new([top_index]).view(1, 1)
            if word == 'EOP':
                del results[-1]
                break
        return results

    def gen_acrostic(self, start_words, prefix_words=None):
        results = []
        start_word_len = len(start_words)
        input_ids = torch.tensor([self.config.word2idx['SOP']]).view(1, 1).long().to(self.config.device)
        hidden = None
        index = 0
        previous_word = 'SOP'
        if prefix_words:
            for word in prefix_words:
                _, hidden = self.model(input_ids, hidden)
                input_ids = input_ids.data.new([self.config.word2idx.get(word, self.config.word2idx['UNK'])]).view(1, 1)
        for _ in range(self.config.max_gen_len):
            output, hidden = self.model(input_ids, hidden)
            top_index = output.data[0].topk(1)[1][0].item()
            word = self.config.idx2word[top_index]
            if previous_word in {'。', '，', 'SOP'}:
                if index == start_word_len:
                    break
                word = start_words[index]
                index += 1
                input_ids = input_ids.data.new([self.config.word2idx.get(word, self.config.word2idx['UNK'])]).view(1, 1)
            else:
                input_ids = input_ids.data.new([self.config.word2idx.get(word, self.config.word2idx['UNK'])]).view(1, 1)
            results.append(word)
            previous_word = word
        return results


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


def build_arg_parser():
    parser = argparse.ArgumentParser(description='RNN poetry baseline runner')
    parser.add_argument('--data-path', default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--max-len', type=int, default=125)
    parser.add_argument('--max-gen-len', type=int, default=200)
    parser.add_argument('--embedding-dim', type=int, default=300)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--predict-prompt', default='丽日照残春')
    parser.add_argument('--acrostic-prompt', default='深度学习')
    parser.add_argument('--no-train', action='store_true')
    parser.add_argument('--no-test', action='store_true')
    parser.add_argument('--no-predict', action='store_true')
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = Config()
    config.do_train = not args.no_train
    config.do_test = not args.no_test
    config.do_predict = not args.no_predict
    config.do_load_model = False
    config.seed = args.seed
    config.data_path = args.data_path
    config.num_epoch = args.epochs
    config.batch_size = args.batch_size
    config.lr = args.lr
    config.weight_decay = args.weight_decay
    config.max_len = args.max_len
    config.max_gen_len = args.max_gen_len
    config.embedding_dim = args.embedding_dim
    config.hidden_dim = args.hidden_dim
    config.predict_prompt = args.predict_prompt
    config.acrostic_prompt = args.acrostic_prompt

    run_name = args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.output_dir) if args.output_dir else DEFAULT_RUNS_DIR / run_name
    ensure_dir(run_dir / 'checkpoints')
    ensure_dir(run_dir / 'logs')
    ensure_dir(run_dir / 'results')
    ensure_dir(run_dir / 'cache')

    config.log_path = str(run_dir / 'logs' / 'train.log')
    config.save_path = str(run_dir / 'checkpoints' / 'best.pt')
    config.load_path = str(run_dir / 'checkpoints' / 'best.pt')
    config.metrics_path = str(run_dir / 'results' / 'metrics.json')
    config.samples_path = str(run_dir / 'results' / 'samples.json')
    config.config_snapshot_path = str(run_dir / 'results' / 'config.json')
    config.pickle_path = str(run_dir / 'cache' / 'peot.npz')
    config.run_dir = str(run_dir)

    set_seed(config.seed)
    set_logger(config.log_path)
    config.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.word2idx = {}
    config.idx2word = {}
    config.logger = logging.getLogger()
    config.logger.info('run_dir=%s', run_dir)

    data, word2idx, idx2word = get_data(config)
    config.word2idx = word2idx
    config.idx2word = idx2word
    train_data, test_data = split_train_test(data, seed=config.seed)

    train_loader = DataLoader(torch.from_numpy(train_data), batch_size=config.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(torch.from_numpy(test_data), batch_size=config.batch_size, shuffle=False, num_workers=2)

    model = PoetryModel2(len(word2idx), config.embedding_dim, config.hidden_dim).to(config.device)
    trainer = Trainer(model, config)
    train_result = trainer.train(train_loader, test_loader if config.do_test else None)

    if os.path.exists(config.save_path):
        model.load_state_dict(torch.load(config.save_path, map_location=config.device))

    samples = {}
    if config.do_predict:
        normal = trainer.generate(config.predict_prompt)
        acrostic = trainer.gen_acrostic(config.acrostic_prompt)
        samples = {
            'normal_prompt': config.predict_prompt,
            'normal': ''.join(normal),
            'acrostic_prompt': config.acrostic_prompt,
            'acrostic': ''.join(acrostic),
        }
        print(''.join(normal))
        print(''.join(acrostic))
        save_json(config.samples_path, samples)

    metrics = {
        'config': serializable_config(config),
        'data': {
            'total_samples': int(len(data)),
            'train_samples': int(len(train_data)),
            'test_samples': int(len(test_data)),
            'vocab_size': int(len(word2idx)),
        },
        'train': train_result,
        'samples': samples,
    }
    save_json(config.metrics_path, metrics)
    save_json(config.config_snapshot_path, serializable_config(config))
    print('run_dir:', run_dir)
    print('saved:', config.metrics_path)


if __name__ == '__main__':
    main()
