"""组合词形、邻接、形态和术语语义的特征向量。"""

from .affixes import affixes
from .context import context
from .lexicon import family
from .orthography import fold, shape

def extract(tokens):
    words = tuple(fold(token.text) for token in tokens)
    return tuple(('bias', 'word=' + word, 'shape=' + shape(tokens[i].text), 'family=' + family(word),
                  *affixes(word), *context(words, i)) for i, word in enumerate(words))
