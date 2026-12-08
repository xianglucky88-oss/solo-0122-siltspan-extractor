"""在文档内提取带相对方向的邻词特征。"""

def context(words, index):
    prior = words[index - 1] if index > 0 else '<FIRST>'
    following = words[index + 1] if index + 1 < len(words) else '<LAST>'
    return 'previous=' + prior, 'next=' + following, 'neighborhood=' + prior + '/' + following
