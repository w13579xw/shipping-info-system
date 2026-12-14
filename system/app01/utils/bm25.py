#!/usr/bin/env python
# -*- coding: utf-8 -*-


"""
#### 使用说明：
1.  **初始化**: 使用 `create_bm25` 函数创建 BM25 实例，指定文档集合和语言类型。
2.  **搜索**: 使用 `bm25_search` 函数执行搜索，返回排序后的文档结果。
3.  **保存/加载**: 使用 `save` 方法保存 BM25 索引，使用 `load_bm25` 函数加载索引。

#### 主要功能：
1.  **文档索引**: 构建文档集合的词频和文档频率索引。
2.  **相似度计算**:  计算查询与文档之间的 BM25 相关性得分。
3.  **多语言支持**:  支持中文、英文和混合语言的文档搜索。
4.  **停用词过滤**:  使用停用词表过滤常用词，提高搜索准确性。

#### 参数说明：

**AbstractBM25 类：**
*   `corpus` (List[str]): 文档集合，每个元素是一个文档字符串。
*   `k1` (float): 控制词频饱和度的参数，默认值为 1.5。
*   `b` (float): 控制文档长度归一化的参数，默认值为 0.75。
*   `stopwords` (tuple): 停用词元组，用于过滤常用词。

**create\_bm25 函数：**
*   `corpus` (List[str]): 文档集合。
*   `language` (str): 语言类型，可选值为 'english'/'en'，'chinese'/'cn'，'mixed'，默认值为 'mixed'。
*   `k1` (float): 控制词频饱和度的参数，默认值为 1.5。
*   `b` (float): 控制文档长度归一化的参数，默认值为 0.75。
*   `stopwords` (tuple): 自定义停用词元组（可选）。

    **返回值**: 返回一个 `EnglishBM25`、`ChineseBM25` 或 `MixedLanguageBM25` 实例。

**bm25\_search 函数：**
*   `corpus` (List[str]): 文档集合。
*   `query` (str): 查询字符串。
*   `language` (str): 语言类型，可选值为 'english'/'en'，'chinese'/'cn'，'mixed'，默认值为 'mixed'。
*   `top_k` (int): 返回结果的数量，默认值为 5。
*   `k1` (float): 控制词频饱和度的参数，默认值为 1.5。
*   `b` (float): 控制文档长度归一化的参数，默认值为 0.75。
*   `stopwords` (tuple): 自定义停用词元组（可选）。

    **返回值**: 返回一个包含文档 ID、BM25 得分和文档内容的列表。

**AbstractBM25.load 函数：**
*   `filepath` (str): 索引文件的路径（.json 或 .pkl）。
*   `corpus` (List[str]): 原始文档集合，用于初始化。

    **返回值**: 返回一个 `EnglishBM25` 或 `ChineseBM25` 实例。

#### 注意事项：
1.  **依赖库**: 确保已安装 `jieba`、`Stemmer` 库。
2.  **编码**:  所有文本数据应使用 UTF-8 编码。
3.  **停用词**:  根据实际需求选择合适的停用词表。

#### 更多信息：
（无）
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict
import math
import jieba
try:
    import Stemmer  # PyStemmer 库，用于英文词干提取
except ImportError:  # 无 C 扩展环境时优雅降级
    Stemmer = None
import re  # 用于英文文本预处理
import json  # 用于保存和加载 JSON 格式
import pickle  # 用于保存和加载 Pickle 格式
from .stopwords import (
    STOPWORDS_EN_PLUS,
    STOPWORDS_CHINESE,
)
from .detect_language import tokenizer_detect_language


# 抽象基类
class AbstractBM25(ABC):
    """
    BM25 抽象基类，定义 BM25 的核心功能。
    """

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75, stopwords: tuple = ()):
        """
        初始化 BM25 模型。

        Args:
            corpus (List[str]): 文档集合，每个元素是一个文档字符串。
            k1 (float): 控制词频饱和度的参数。
            b (float): 控制文档长度归一化的参数。
            stopwords (tuple): 停用词元组。

        Raises:
            ValueError: 如果 corpus 为空。
        """
        if not corpus:
            raise ValueError("Corpus cannot be empty")
        self.corpus: List[str] = corpus  # 文档集合
        self.k1: float = k1  # BM25 参数 k1
        self.b: float = b  # BM25 参数 b
        self.stopwords: set = set(stopwords)  # 转换为 set 以提高查找效率
        self.doc_count: int = len(corpus)  # 文档数量

        # 分词后的文档集合，由子类实现
        self.tokenized_corpus: List[List[str]] = self._tokenize_corpus()

        # 计算每个文档的长度（词数）
        self.doc_lengths: List[int] = [len(tokens) for tokens in self.tokenized_corpus]

        # 计算平均文档长度
        self.avg_doc_length: float = sum(self.doc_lengths) / self.doc_count if self.doc_count > 0 else 0

        # 词频和文档频率
        self.df: Dict[str, int] = {}  # 文档频率
        self.tf: List[Dict[str, int]] = []  # 词频矩阵
        self._build_index()

    @abstractmethod
    def _tokenize(self, text: str) -> List[str]:
        """
        抽象方法：对文本进行分词。

        Args:
            text (str): 待分词的文本。

        Returns:
            List[str]: 分词后的词语列表。
        """
        pass

    def _tokenize_corpus(self) -> List[List[str]]:
        """
        对整个文档集合进行分词。

        Returns:
            List[List[str]]: 分词后的文档集合。
        """
        return [self._tokenize(doc) for doc in self.corpus]

    def _build_index(self):
        """
        构建词频和文档频率索引。
        """
        for doc_id, tokens in enumerate(self.tokenized_corpus):
            term_freq = {}
            for term in tokens:
                term_freq[term] = term_freq.get(term, 0) + 1
            self.tf.append(term_freq)
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def _score(self, query_tokens: List[str], doc_id: int) -> float:
        """
        计算查询与文档的 BM25 得分。

        Args:
            query_tokens (List[str]): 查询分词后的词语列表。
            doc_id (int): 文档 ID。

        Returns:
            float: BM25 得分。
        """
        score = 0.0
        doc_len = self.doc_lengths[doc_id]

        for term in query_tokens:
            if term not in self.df:
                continue

            idf = math.log((self.doc_count - self.df[term] + 0.5) /
                           (self.df[term] + 0.5) + 1.0)

            term_freq = self.tf[doc_id].get(term, 0)
            tf_part = term_freq * (self.k1 + 1) / \
                      (term_freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length))

            score += idf * tf_part

        return score

    def search(self, query: str, top_k: int = 5) -> List[tuple]:
        """
        执行搜索并返回排序后的结果。

        Args:
            query (str): 查询字符串。
            top_k (int): 返回结果的数量。

        Returns:
            List[tuple]: 排序后的结果列表，每个元素是一个 (doc_id, score) 元组。

        Raises:
            ValueError: 如果 top_k 小于 1。
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_tokens = self._tokenize(query)
        scores = [(doc_id, self._score(query_tokens, doc_id))
                  for doc_id in range(self.doc_count)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    @classmethod
    def _from_saved_state(cls, data: dict, corpus: List[str]):
        """从已序列化状态直接恢复索引，跳过重复全量分词。"""
        obj = cls.__new__(cls)
        obj.corpus = corpus
        obj.k1 = data['k1']
        obj.b = data['b']
        obj.stopwords = set(data['stopwords'])
        obj.doc_count = len(corpus)
        obj.tokenized_corpus = []
        obj.df = data['df']
        obj.tf = data['tf']
        obj.doc_lengths = data.get('doc_lengths') or [sum(tf_doc.values()) for tf_doc in obj.tf]
        obj.avg_doc_length = sum(obj.doc_lengths) / len(obj.doc_lengths) if obj.doc_lengths else 0
        return obj

    def save(self, filepath: str):
        """
        将 BM25 索引保存到文件（支持 JSON 和 Pickle 格式）。
        """
        if isinstance(self, MixedLanguageBM25):
            lang = 'mixed'
        elif isinstance(self, EnglishBM25):
            lang = 'english'
        else:
            lang = 'chinese'

        data = {
            'df': self.df,
            'tf': self.tf,
            'doc_lengths': self.doc_lengths,
            'k1': self.k1,
            'b': self.b,
            'language': lang,
            'stopwords': list(self.stopwords),
            'stopwords_en': list(getattr(self, 'stopwords_en', ())),
            'stopwords_cn': list(getattr(self, 'stopwords_cn', ())),
        }
        if filepath.endswith('.json'):
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        elif filepath.endswith('.pkl'):
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
        else:
            raise ValueError("Unsupported file extension. Use .json or .pkl.")

    @classmethod
    def load(cls, filepath: str, corpus: List[str]):
        """
        从文件加载 BM25 索引（支持 JSON 和 Pickle 格式）。
        """
        if filepath.endswith('.json'):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif filepath.endswith('.pkl'):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
        else:
            raise ValueError("Unsupported file extension. Use .json or .pkl.")

        language = data['language']
        if language == 'english':
            bm25 = EnglishBM25._from_saved_state(data, corpus)
            bm25.stemmer = Stemmer.Stemmer('english') if Stemmer else None
            return bm25
        elif language == 'chinese':
            return ChineseBM25._from_saved_state(data, corpus)
        elif language == 'mixed':
            bm25 = MixedLanguageBM25._from_saved_state(data, corpus)
            bm25.stopwords_en = set(data.get('stopwords_en') or STOPWORDS_EN_PLUS)
            bm25.stopwords_cn = set(data.get('stopwords_cn') or STOPWORDS_CHINESE)
            bm25.stemmer = Stemmer.Stemmer('english') if Stemmer else None
            return bm25
        else:
            raise ValueError("Unsupported language in saved data.")


# 英文 BM25 实现（使用 PyStemmer 和停用词）
class EnglishBM25(AbstractBM25):
    """
    英文 BM25 实现，使用 PyStemmer 进行词干提取和停用词过滤。
    """

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75, stopwords: tuple = STOPWORDS_EN_PLUS):
        self.stemmer = Stemmer.Stemmer('english') if Stemmer else None  # 初始化英文词干提取器
        super().__init__(corpus, k1, b, stopwords)

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
        tokens = text.split()
        if self.stemmer:
            return [self.stemmer.stemWord(token) for token in tokens if token and token not in self.stopwords]
        return [token for token in tokens if token and token not in self.stopwords]


# 中文 BM25 实现
class ChineseBM25(AbstractBM25):
    """
    中文 BM25 实现，使用 jieba 分词和停用词过滤。
    """

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75, stopwords: tuple = STOPWORDS_CHINESE):
        super().__init__(corpus, k1, b, stopwords)

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
        tokens = jieba.cut(text)
        return [token for token in tokens if token and token not in self.stopwords]


class MixedLanguageBM25(AbstractBM25):
    """
    混合语言 BM25 实现，自动检测语言并使用相应的分词器和停用词过滤。
    """

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75, stopwords_en: tuple = STOPWORDS_EN_PLUS,
                 stopwords_cn: tuple = STOPWORDS_CHINESE):
        self.stopwords_en = set(stopwords_en)
        self.stopwords_cn = set(stopwords_cn)
        self.stemmer = Stemmer.Stemmer('english') if Stemmer else None
        super().__init__(corpus, k1, b, stopwords_en + stopwords_cn)

    def _tokenize(self, text: str) -> List[str]:
        language = tokenizer_detect_language(text)
        if language == 'en':
            cleaned = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text.lower())
            tokens = cleaned.split()
            if self.stemmer:
                return [self.stemmer.stemWord(t) for t in tokens if t and t not in self.stopwords_en]
            return [t for t in tokens if t and t not in self.stopwords_en]
        cleaned = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
        return [t for t in jieba.cut(cleaned) if t and t not in self.stopwords_cn]


# 工厂函数
def create_bm25(corpus: List[str],
                language: str = 'mixed',
                k1: float = 1.5,
                b: float = 0.75,
                stopwords: tuple = None):
    """
    创建 BM25 实例的工厂函数。

    Args:
        corpus (List[str]): 文档集合。
        language (str): 语言类型 ('english' 或 'chinese')。
        k1 (float): 控制词频饱和度的参数。
        b (float): 控制文档长度归一化的参数。
        stopwords (tuple): 自定义停用词元组（可选）。

    Returns:
        AbstractBM25: BM25 实例。

    Raises:
        ValueError: 如果语言类型不支持。
    """
    language = language.lower()
    if language in ['english', 'en']:
        stopwords = stopwords if stopwords is not None else STOPWORDS_EN_PLUS
        return EnglishBM25(corpus, k1, b, stopwords)
    elif language in ['chinese', 'cn']:
        stopwords = stopwords if stopwords is not None else STOPWORDS_CHINESE
        return ChineseBM25(corpus, k1, b, stopwords)
    elif language in ['mixed']:
        stopwords_en = stopwords if stopwords is not None else STOPWORDS_EN_PLUS
        stopwords_cn = stopwords if stopwords is not None else STOPWORDS_CHINESE
        return MixedLanguageBM25(corpus, k1, b, stopwords_en, stopwords_cn)
    else:
        raise ValueError("Unsupported language. Please choose 'english/en', 'chinese/cn', or 'mixed'.")


def load_bm25(filepath: str, corpus: List[str]):
    """
    从文件加载 BM25 实例。

    Args:
        filepath (str): 索引文件的路径（.json 或 .pkl）。
        corpus (List[str]): 原始文档集合，用于初始化。

    Returns:
        AbstractBM25: BM25 实例。
    """
    return AbstractBM25.load(filepath, corpus)


# 通用的搜索函数
def bm25_search(corpus: List[str], query: str,
                language: str = 'mixed', top_k: int = 5,
                k1: float = 1.5,
                b: float = 0.75,
                stopwords: tuple = None) -> List[Tuple[int, float, str]]:
    """
    执行 BM25 搜索。

    Args:
        corpus (List[str]): 文档集合。
        query (str): 查询字符串。
        language (str): 语言类型 ('english' 或 'chinese')。
        top_k (int): 返回结果的数量。
        k1 (float): 控制词频饱和度的参数。
        b (float): 控制文档长度归一化的参数。
        stopwords (tuple): 自定义停用词元组（可选）。

    Returns:
        List[Tuple[int, float, str]]: 搜索结果列表，包含文档 ID、BM25 得分和文档内容。
    """
    bm25 = create_bm25(corpus, language, k1, b, stopwords)
    results = bm25.search(query, top_k)
    return [(doc_id, score, corpus[doc_id]) for doc_id, score in results]
