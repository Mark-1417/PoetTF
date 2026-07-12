import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypinyin import Style, lazy_pinyin

plt.rcParams['font.family'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

ROOT_DIR = Path(__file__).resolve().parents[1]
SPECIAL_TOKENS = {'<PAD>', '<SOP>', '<EOP>', '<UNK>', '<PLACEHOLDER>', '[UNK]', '[PLACEHOLDER]'}
PUNC_REG = re.compile(r'[，。！？；、,.!?;:\n\r\t ]+')
QUALIFY_THRESHOLD = {'format_min': 0.8, 'repeat_max': 0.2}
DEFAULT_TEST_SET = [
    {'id': 'classic_prefix', 'mode': 'prefix_continue', 'genre': 'wuyan_lvshi', 'prompt': '丽日照残春'},
    {'id': 'classic_cangtou', 'mode': 'cangtou', 'genre': 'qiyan_jueju', 'prompt': '深度学习'},
    {'id': 'qjj_prefix', 'mode': 'prefix_continue', 'genre': 'qiyan_jueju', 'prompt': '黄河远上白云间'},
    {'id': 'qjj_cangtou', 'mode': 'cangtou', 'genre': 'qiyan_jueju', 'prompt': '了身脱命'},
    {'id': 'wjj_1', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '归乡'},
    {'id': 'wjj_2', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '咏物'},
    {'id': 'wjj_3', 'mode': 'normal', 'genre': 'wuyan_jueju', 'prompt': '田园'},
    {'id': 'qjj_2', 'mode': 'normal', 'genre': 'qiyan_jueju', 'prompt': '黄昏'},
    {'id': 'qjj_3', 'mode': 'normal', 'genre': 'qiyan_jueju', 'prompt': '秋日'},
    {'id': 'wlv_1', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '山雨'},
    {'id': 'wlv_2', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '江月'},
    {'id': 'wlv_3', 'mode': 'normal', 'genre': 'wuyan_lvshi', 'prompt': '春山'},
    {'id': 'qlv_1', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '长安春望'},
    {'id': 'qlv_2', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '秋夜登楼'},
    {'id': 'qlv_3', 'mode': 'normal', 'genre': 'qiyan_lvshi', 'prompt': '都市生活'},
]


def ensure_dir(path):
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)


def load_json_or_jsonl(path):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(path)
    if source.suffix.lower() == '.jsonl':
        with source.open('r', encoding='utf-8-sig') as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with source.open('r', encoding='utf-8-sig') as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    return [data]


def load_test_set(path):
    if path and Path(path).exists():
        items = load_json_or_jsonl(path)
        return [
            {
                'id': item.get('id', ''),
                'mode': item.get('mode', 'normal'),
                'genre': item.get('genre', 'qiyan_jueju'),
                'prompt': item.get('prompt', ''),
                'keywords': item.get('keywords'),
            }
            for item in items
        ]
    return DEFAULT_TEST_SET


class PoemEvaluator:
    def __init__(self, train_data_path=None):
        self.train_texts = set()
        if train_data_path:
            self.load_training_corpus(train_data_path)

    @staticmethod
    def copy_key(text):
        return re.sub(r'[，。！？；、,.!?;:\s\[\]【】（）()<>《》]', '', text)

    def load_training_corpus(self, path):
        if not path or not Path(path).exists():
            return
        for item in load_json_or_jsonl(path):
            text = item.get('content') or item.get('poem') or item.get('generated') or ''
            if text:
                self.train_texts.add(self.copy_key(str(text)))

    def clean(self, text):
        text = str(text).replace('\n', '').replace(' ', '')
        sentences = [s for s in PUNC_REG.split(text) if s]
        pure_char = PUNC_REG.sub('', text)
        return sentences, pure_char

    def token_leak(self, text):
        return {'token_leak_num': sum(text.count(tok) for tok in SPECIAL_TOKENS)}

    def keyword_check(self, text, meta):
        keywords = meta.get('keywords')
        if keywords is None:
            keywords = [meta.get('prompt', '')] if meta.get('mode') == 'normal' else []
        elif isinstance(keywords, str):
            keywords = [keywords]
        keywords = [word for word in keywords if word]
        hit = sum(1 for word in keywords if word in text)
        return {
            'keyword_count': len(keywords),
            'keyword_hit_count': hit,
            'keyword_coverage': round(hit / len(keywords), 4) if keywords else 0.0,
        }

    def train_copy_check(self, text):
        if not self.train_texts:
            return {'train_exact_copy': -1}
        return {'train_exact_copy': int(self.copy_key(text) in self.train_texts)}

    def format_score(self, sentences, genre):
        if genre == 'wuyan_jueju':
            std_word, std_sent = 5, 4
        elif genre == 'qiyan_jueju':
            std_word, std_sent = 7, 4
        elif genre == 'wuyan_lvshi':
            std_word, std_sent = 5, 8
        elif genre == 'qiyan_lvshi':
            std_word, std_sent = 7, 8
        else:
            return {'format_score': 1.0, 'sent_count': len(sentences)}
        sent_standard = 1 if len(sentences) == std_sent else 0
        word_standard = sum(1 for s in sentences if len(s) == std_word) / std_sent
        return {'format_score': round((sent_standard + word_standard) / 2, 4), 'sent_count': len(sentences)}

    def repeat_rate(self, pure_char, sentences):
        if not pure_char:
            return {'char_repeat': 0.0, 'bigram_repeat': 0.0, 'unique_word_rate': 0.0}
        char_counter = Counter(pure_char)
        char_repeat = sum(v - 1 for v in char_counter.values() if v > 1) / len(pure_char)
        bigrams = []
        for s in sentences:
            bigrams.extend([s[i:i + 2] for i in range(len(s) - 1)])
        bg_repeat = 0.0
        if bigrams:
            bg_counter = Counter(bigrams)
            bg_repeat = sum(v - 1 for v in bg_counter.values() if v > 1) / len(bigrams)
        return {
            'char_repeat': round(char_repeat, 4),
            'bigram_repeat': round(bg_repeat, 4),
            'unique_word_rate': round(len(char_counter) / len(pure_char), 4),
        }

    def cangtou_check(self, sentences, head_str):
        if len(sentences) < 4 or len(head_str) < 4:
            return {'cangtou_acc': 0.0}
        hit = sum(1 for i in range(4) if sentences[i][0] == head_str[i])
        return {'cangtou_acc': round(hit / 4, 4)}

    def get_rhyme(self, char):
        finals = lazy_pinyin(char, style=Style.FINALS, strict=False)
        if not finals:
            return ''
        yun = finals[0]
        yun_map = {
            'i': 'i', 'u': 'u', 'v': 'u',
            'a': 'a', 'ia': 'a', 'ua': 'a',
            'o': 'o', 'uo': 'o', 'e': 'e', 'ie': 'e', 've': 'e',
            'ai': 'ai', 'uai': 'ai', 'ei': 'ei', 'ui': 'ei',
            'ao': 'ao', 'iao': 'ao', 'ou': 'ou', 'iu': 'ou',
            'an': 'an', 'ian': 'an', 'uan': 'an', 'van': 'an',
            'en': 'en', 'in': 'en', 'un': 'en', 'vn': 'en',
            'ang': 'ang', 'iang': 'ang', 'uang': 'ang',
            'eng': 'eng', 'ing': 'eng', 'ong': 'eng', 'iong': 'eng',
        }
        return yun_map.get(yun, yun)

    def rhyme_check(self, sentences, genre):
        if genre not in ('wuyan_jueju', 'qiyan_jueju', 'wuyan_lvshi', 'qiyan_lvshi') or len(sentences) < 4:
            return {'rhyme_ok': 0, 'rhyme_2': '', 'rhyme_4': ''}
        yun2 = self.get_rhyme(sentences[1][-1])
        yun4 = self.get_rhyme(sentences[3][-1])
        return {'rhyme_ok': int(yun2 == yun4 and yun2 != ''), 'rhyme_2': yun2, 'rhyme_4': yun4}

    def single_eval(self, text, meta):
        sentences, pure_text = self.clean(text)
        res = {}
        res.update(self.token_leak(text))
        res.update(self.keyword_check(text, meta))
        res.update(self.train_copy_check(text))
        res.update(self.format_score(sentences, meta.get('genre')))
        res.update(self.repeat_rate(pure_text, sentences))
        if meta.get('mode') == 'cangtou':
            res.update(self.cangtou_check(sentences, meta.get('prompt', '')))
        else:
            res['cangtou_acc'] = 0.0
        res.update(self.rhyme_check(sentences, meta.get('genre')))
        res['prompt'] = meta.get('prompt', '')
        res['genre'] = meta.get('genre', '')
        res['mode'] = meta.get('mode', 'normal')
        res['raw_poem'] = text
        total = res['format_score'] * 0.3 + (1 - res['bigram_repeat']) * 0.3 + res['unique_word_rate'] * 0.2
        if res['rhyme_ok'] == 1:
            total += 0.15
        if meta.get('mode') == 'cangtou':
            total += res['cangtou_acc'] * 0.05
        res['total_score'] = round(total, 4)
        return res

    def is_qualified(self, eval_result, meta):
        if eval_result['format_score'] < QUALIFY_THRESHOLD['format_min']:
            return False, f"格式分{eval_result['format_score']}不足阈值"
        if eval_result['token_leak_num'] > 0:
            return False, f"存在特殊标记泄露{eval_result['token_leak_num']}个"
        if eval_result.get('train_exact_copy') == 1:
            return False, '与训练集诗歌完全相同'
        if eval_result['bigram_repeat'] > QUALIFY_THRESHOLD['repeat_max']:
            return False, f"短语重复率{eval_result['bigram_repeat']}过高"
        if meta.get('mode') == 'cangtou' and eval_result['cangtou_acc'] < 1.0:
            return False, f"藏头匹配不全{eval_result['cangtou_acc']}"
        if eval_result['rhyme_ok'] == 0:
            return False, '二四句不押韵'
        return True, '合格'

    def batch_run(self, meta_list, poem_list, save_file):
        rows = [self.single_eval(poem, meta) for meta, poem in zip(meta_list, poem_list)]
        df = pd.DataFrame(rows)
        ensure_dir(Path(save_file).parent)
        df.to_csv(save_file, encoding='utf-8-sig', index=False)
        print(f'评估报表已保存：{save_file}')
        return df


def load_generated_jsonl(path):
    meta_list, poem_list = [], []
    for item in load_json_or_jsonl(path):
        poem = (item.get('poem') or item.get('content') or '').strip()
        if not poem:
            continue
        meta_list.append({
            'mode': item.get('mode', 'normal'),
            'genre': item.get('genre', 'qiyan_jueju'),
            'prompt': item.get('prompt', ''),
            'keywords': item.get('keywords'),
        })
        poem_list.append(poem)
    return meta_list, poem_list


def draw_compare_fig(rnn_df, trans_df, output_dir, prompt_names):
    ensure_dir(output_dir)
    x = np.arange(len(prompt_names))
    width = 0.35
    plt.figure(figsize=(14, 6))
    plt.bar(x - width / 2, rnn_df['total_score'].values, width, label='RNN模型', color='#ff7f7f')
    plt.bar(x + width / 2, trans_df['total_score'].values, width, label='Transformer模型', color='#63b8ff')
    plt.xticks(x, prompt_names, rotation=30)
    plt.ylabel('综合总分')
    plt.title('测试题目综合得分对比')
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'prompt_total_score_compare.png')
    plt.close()


def build_arg_parser():
    parser = argparse.ArgumentParser(description='古诗生成统一评估脚本')
    parser.add_argument('--mode', choices=['jsonl', 'compare', 'single'], default='jsonl')
    parser.add_argument('--train-data', default=str(ROOT_DIR / 'data' / 'processed' / 'all.jsonl'))
    parser.add_argument('--test-set', default=str(ROOT_DIR / 'evaluation' / 'test_set.jsonl'))
    parser.add_argument('--output-dir', default=str(ROOT_DIR / 'evaluation' / 'reports'))
    parser.add_argument('--generated-jsonl', default=None)
    parser.add_argument('--rnn-jsonl', default=None)
    parser.add_argument('--transformer-jsonl', default=None)
    parser.add_argument('--rnn-file', default=None)
    parser.add_argument('--transformer-file', default=None)
    parser.add_argument('--single-poem', default=None)
    parser.add_argument('--single-prompt-index', type=int, default=0)
    return parser


def load_poem_from_txt(path, expected_count=None):
    poems = [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if expected_count is not None and len(poems) != expected_count:
        raise ValueError(f'文件{path}中诗句数为{len(poems)}，应为{expected_count}')
    return poems


def main():
    args = build_arg_parser().parse_args()
    ensure_dir(args.output_dir)
    test_set = load_test_set(args.test_set)
    evaluator = PoemEvaluator(args.train_data)

    if args.mode == 'jsonl':
        if not args.generated_jsonl:
            raise ValueError('jsonl 模式需要 --generated-jsonl')
        meta_list, poem_list = load_generated_jsonl(args.generated_jsonl)
        if not poem_list:
            raise ValueError('JSONL中没有可评估的poem字段')
        evaluator.batch_run(meta_list, poem_list, Path(args.output_dir) / 'batch_eval.csv')
        return

    if args.mode == 'single':
        if args.single_poem is None:
            raise ValueError('single 模式需要 --single-poem')
        meta = test_set[min(max(args.single_prompt_index, 0), len(test_set) - 1)]
        res = evaluator.single_eval(args.single_poem, meta)
        ok, msg = evaluator.is_qualified(res, meta)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f'是否合格：{ok} | 原因：{msg}')
        return

    if args.mode == 'compare':
        if args.rnn_jsonl and args.transformer_jsonl:
            rnn_meta, rnn_poems = load_generated_jsonl(args.rnn_jsonl)
            trans_meta, trans_poems = load_generated_jsonl(args.transformer_jsonl)
            test_set = rnn_meta
        else:
            if not args.rnn_file or not args.transformer_file:
                raise ValueError('compare 模式需要 --rnn-file 和 --transformer-file，或同时提供 --rnn-jsonl 和 --transformer-jsonl')
            rnn_poems = load_poem_from_txt(args.rnn_file, expected_count=len(test_set))
            trans_poems = load_poem_from_txt(args.transformer_file, expected_count=len(test_set))
        rnn_csv = Path(args.output_dir) / 'rnn_eval.csv'
        trans_csv = Path(args.output_dir) / 'transformer_eval.csv'
        df_rnn = evaluator.batch_run(test_set, rnn_poems, rnn_csv)
        df_trans = evaluator.batch_run(test_set, trans_poems, trans_csv)
        draw_compare_fig(df_rnn, df_trans, ROOT_DIR / 'evaluation' / 'figures', [item['prompt'] for item in test_set])
        summary = {
            'rnn_mean_total_score': float(df_rnn['total_score'].mean()),
            'transformer_mean_total_score': float(df_trans['total_score'].mean()),
            'rnn_qualified_rate': float((df_rnn['total_score'] >= 0).mean()),
            'transformer_qualified_rate': float((df_trans['total_score'] >= 0).mean()),
        }
        with open(Path(args.output_dir) / 'summary.json', 'w', encoding='utf-8') as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)
        print('对比评估完成')
        return


if __name__ == '__main__':
    main()


