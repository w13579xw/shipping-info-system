"""Answer public demo questions from the V2 port knowledge graph source data."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[3] / '模块' / '港口信息爬取及构建知识图谱' / 'port_data.json'
GROUP_FIELDS = {
    '港口': ('港口代码', '港口中文', '港口英文'),
    '城市': ('城市中文', '城市英文'),
    '国家或地区': ('国家中文', '国家英文'),
    '航线': ('航线中文', '航线英文'),
}
HELP = '港口资料暂时无法回答这个问题。可以试试“CNSHA 是哪个港口”“上海有哪些港口”“荷兰有哪些港口”或“东南亚航线有哪些港口”。'


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(text.split())


@lru_cache(maxsize=1)
def port_index():
    records = json.loads(SOURCE.read_text(encoding='utf-8'))
    index = {group: {} for group in GROUP_FIELDS}
    for row in records:
        code = (row.get('港口代码') or '').strip()
        if not code or not (row.get('港口中文') or row.get('港口英文')):
            continue
        for group, fields in GROUP_FIELDS.items():
            for field in fields:
                key = normalize(row.get(field) or '')
                if key:
                    index[group].setdefault(key, {}).setdefault(code, row)
    return index


def answer_port_question(question):
    query = re.sub(r'^(?:请问|查询|查一下)\s*', '', normalize(question)).strip(' ?!.。！？')
    listing = re.fullmatch(r'(.+?)(?:有哪些港口|有什么港口|的港口有哪些|的港口|港口列表)', query)
    detail = re.fullmatch(
        r'(.+?)\s*(?:的)?(?:港口代码(?:是什么|是多少)?|代码(?:是什么|是多少)?|'
        r'是哪个港口|在哪里|在哪|位于哪里|在哪个国家|属于哪个国家|属于哪条航线|港口信息|港口资料)',
        query,
    )
    name = (listing or detail).group(1).strip() if listing or detail else query
    if name.endswith('航线'):
        groups = ('航线',)
        names = (name, name[:-2])
    elif listing:
        groups = ('城市', '国家或地区', '航线')
        names = (name,)
    else:
        groups = ('港口',) if detail else tuple(GROUP_FIELDS)
        names = (name, name[:-1]) if name.endswith('港') else (name,)

    index = port_index()
    for group in groups:
        for alias in names:
            matches = index[group].get(alias)
            if matches:
                rows = sorted(matches.values(), key=lambda row: row['港口代码'])
                return format_ports(group, rows)
    return HELP


def format_ports(group, rows):
    limit = 5 if group == '港口' else 15
    lines = [f'按{group}查到 {len(rows)} 个港口。']
    for row in rows[:limit]:
        name = row.get('港口中文') or row['港口英文']
        line = f"{name}（{row['港口代码']}）"
        if group == '港口':
            for label, field in (('英文名', '港口英文'), ('城市', '城市中文'),
                                 ('国家或地区', '国家中文'), ('航线分类', '航线中文')):
                if row.get(field):
                    line += f' · {label}：{row[field]}'
        lines.append(line)
    if len(rows) > limit:
        lines.append(f'以上列出前 {limit} 个，可用具体港名或代码继续查询。')
    lines.append('来源：V2.0 港口资料。航线分类以原始资料为准。')
    return '\n'.join(lines)
