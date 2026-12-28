"""Build character-name glossaries from public databases, without an LLM.

Only the work title typed by the user is sent. All functions block on the
network, so callers run them outside the Qt main thread.
"""

from dataclasses import dataclass
import html
import re
from typing import Callable, Dict, Iterable, List, Tuple
from urllib.parse import quote

import requests

from ballontranslator.utils.logger import logger as LOGGER

from .glossary import GlossaryEntry


WIKIPEDIA = 'Wikipedia'
BANGUMI = 'Bangumi'

_WIKIPEDIA_API = 'https://zh.wikipedia.org/w/api.php'
_BANGUMI_SEARCH_API = 'https://api.bgm.tv/v0/search/subjects'
# Bangumi's v0 API needs one request per character for Chinese names; this one
# returns them with the list.
_BANGUMI_CHARACTERS_API = 'https://next.bgm.tv/p1/subjects/{}/characters'
_BANGUMI_PAGE_SIZE = 100
_BANGUMI_BOOK_ANIME_GAME = (1, 2, 4)
_CHARACTER_LIST_SUFFIX = '角色列表'
_MAX_WORKS_PER_SOURCE = 6
_TIMEOUT_SECONDS = 20
_HEADERS = {'User-Agent': 'manga-glossary-lookup/1.0'}

_JAPANESE = '\x01'
_HEADING = re.compile(r'<(dt|h[3-5])\b[^>]*>(.*?)</\1>', re.DOTALL)
# A translated name, then parentheses that may hold one more level (the reading).
_NAME_WITH_ORIGINAL = re.compile(
    r'([^（）]+)（' + _JAPANESE + r'((?:[^（）]|（[^（）]*）)*)）'
)
_KANJI = '\u3400-\u9fff々〆ヶ'
_KANJI_ONLY = re.compile(f'[{_KANJI}]+')
_KANJI_THEN_KANA = re.compile(f'([{_KANJI}]+)([ぁ-ゖー]+|[ァ-ヺー]+)')
# Glyph selectors are invisible, but OCR never returns them.
_IGNORED_IN_NAMES = re.compile('[\\s\ufe00-\ufe0f\U000e0100-\U000e01ef]+')
_SHORT_KANA = re.compile('[ぁ-ゖー]{1,3}|[ァ-ヺー]{1,2}')


@dataclass(frozen=True)
class GlossaryWork:
    """One work found in a public database.

    >>> GlossaryWork(WIKIPEDIA, '鬼滅之刃', '鬼滅之刃').source
    'Wikipedia'
    """

    source: str
    key: str
    title: str


def search_works(
    query: str,
    traditional: bool,
) -> Tuple[List[GlossaryWork], List[str]]:
    """Return matching works and the names of sources that did not answer."""
    works: List[GlossaryWork] = []
    failed: List[str] = []
    for source, search in (
        (WIKIPEDIA, _search_wikipedia),
        (BANGUMI, _search_bangumi),
    ):
        try:
            works.extend(search(query, traditional)[:_MAX_WORKS_PER_SOURCE])
        except (requests.RequestException, ValueError, LookupError) as error:
            LOGGER.warning('%s search failed: %s', source, error)
            failed.append(source)
    return works, failed


def fetch_character_names(
    work: GlossaryWork,
    traditional: bool,
) -> List[GlossaryEntry]:
    """Return the work's character names, main characters first."""
    if work.source == WIKIPEDIA:
        pairs = _fetch_wikipedia_names(work.key, traditional)
    else:
        pairs = _fetch_bangumi_names(work.key, traditional)
    return build_name_entries(pairs)


def work_url(work: GlossaryWork) -> str:
    """Return the page to credit for a work's names.

    >>> work_url(GlossaryWork(BANGUMI, '428735', 'MyGO'))
    'https://bgm.tv/subject/428735'
    """
    if work.source == WIKIPEDIA:
        return 'https://zh.wikipedia.org/wiki/' + quote(work.key)
    return 'https://bgm.tv/subject/' + work.key


def build_name_entries(
    pairs: Iterable[Tuple[str, str]],
) -> List[GlossaryEntry]:
    """Add separate family and given names, keeping the first translation.

    Dialogue rarely uses full names, while glossary matching is literal.

    >>> [(e.source, e.translation)
    ...  for e in build_name_entries([('竈門 炭治郎', '竈門炭治郎')])]
    [('竈門炭治郎', '竈門炭治郎'), ('竈門', '竈門'), ('炭治郎', '炭治郎')]
    """
    entries: Dict[str, GlossaryEntry] = {}
    for original, translation in pairs:
        for source, target in (
            (original, translation),
            *_name_parts(original, translation),
        ):
            source = _IGNORED_IN_NAMES.sub('', source)
            if source and target:
                entries.setdefault(
                    source.casefold(), GlossaryEntry(source, target)
                )
    return list(entries.values())


def is_ambiguous_name(source: str) -> bool:
    """Tell whether a name is so short that it also matches ordinary words.

    >>> [is_ambiguous_name(name) for name in ('ひとり', '燈', '炭治郎', 'コナン')]
    [True, True, False, False]
    """
    return len(source) < 2 or _SHORT_KANA.fullmatch(source) is not None


def _name_parts(original: str, translation: str) -> List[Tuple[str, str]]:
    """Pair family and given names where the boundary is certain enough.

    >>> _name_parts('長崎そよ', '長崎爽世')
    [('長崎', '長崎'), ('そよ', '爽世')]
    >>> _name_parts('メアリー・世良', '瑪麗·世良')
    [('メアリー', '瑪麗'), ('世良', '世良')]
    >>> _name_parts('フリーレン', '芙莉蓮')
    []
    """
    parts = re.split(r'[\s・＝=]+', original.strip())
    translated_parts = re.split(r'[\s·・‧]+', translation.strip())
    if len(parts) == len(translated_parts) and len(parts) > 1:
        return list(zip(parts, translated_parts))
    if len(translated_parts) > 1:
        return []

    if len(parts) == 1:
        name = parts[0]
        mixed = _KANJI_THEN_KANA.fullmatch(name)
        if mixed is not None:
            parts = list(mixed.groups())
        elif (
            len(name) == len(translation) == 4
            and _KANJI_ONLY.fullmatch(name)
        ):
            # Kanji carry over one by one, so a wrong split is still harmless.
            parts = [name[:2], name[2:]]
    if len(parts) != 2:
        return []
    family, given = parts
    # A kanji family name keeps its length in Chinese; a kana one does not.
    if (
        not _KANJI_ONLY.fullmatch(family)
        or len(translation) <= len(family)
        or (
            _KANJI_ONLY.fullmatch(given)
            and len(translation) != len(family) + len(given)
        )
    ):
        return []
    return [
        (family, translation[:len(family)]),
        (given, translation[len(family):]),
    ]


def _get_json(url: str, **kwargs) -> dict:
    response = requests.get(
        url, headers=_HEADERS, timeout=_TIMEOUT_SECONDS, **kwargs
    )
    response.raise_for_status()
    return response.json()


def _search_wikipedia(query: str, traditional: bool) -> List[GlossaryWork]:
    data = _get_json(_WIKIPEDIA_API, params={
        'action': 'query',
        'list': 'search',
        'srsearch': query,
        'srlimit': _MAX_WORKS_PER_SOURCE,
        'format': 'json',
        'formatversion': 2,
    })
    return [
        GlossaryWork(WIKIPEDIA, item['title'], item['title'])
        for item in data['query']['search']
    ]


def _fetch_wikipedia_names(
    title: str,
    traditional: bool,
) -> List[Tuple[str, str]]:
    """Read the work's character list page, or the work page without one."""
    base_title = re.sub(r'\s*\([^()]*\)$', '', title)
    titles = [title]
    if not title.endswith(_CHARACTER_LIST_SUFFIX):
        titles.insert(0, base_title + _CHARACTER_LIST_SUFFIX)
    for page_title in titles:
        data = _get_json(_WIKIPEDIA_API, params={
            'action': 'parse',
            'page': page_title,
            'prop': 'text',
            'variant': 'zh-tw' if traditional else 'zh-cn',
            'redirects': 1,
            'format': 'json',
            'formatversion': 2,
        })
        if 'parse' not in data:
            if data['error']['code'] == 'missingtitle':
                continue
            raise ValueError(data['error']['code'])
        names = parse_wikipedia_names(data['parse']['text'])
        if names:
            return names
    return []


def parse_wikipedia_names(page_html: str) -> List[Tuple[str, str]]:
    """Read (Japanese, Chinese) names from rendered character headings.

    Only definition terms and subheadings name characters; Japanese text in
    the prose is mostly attack names and titles.

    >>> parse_wikipedia_names(
    ...     '<dt>富岡義勇<span>（<span lang="ja">冨岡 義勇<small>／</small>'
    ...     'とみおか ぎゆう</span>，Tomioka Giyuu）</span></dt>')
    [('冨岡 義勇', '富岡義勇')]
    """
    names: List[Tuple[str, str]] = []
    for heading in _HEADING.finditer(page_html):
        text = re.sub(
            r'<(sup|style)\b.*?</\1>', '', heading[2], flags=re.DOTALL
        )
        text = re.sub(r'<span lang="ja"[^>]*>', _JAPANESE, text)
        text = html.unescape(re.sub(r'<[^>]+>', '', text))
        for match in _NAME_WITH_ORIGINAL.finditer(text):
            translations = match[1].replace(_JAPANESE, '').strip('、 \n')
            originals = re.split(
                '[／/（，,]', match[2].replace(_JAPANESE, '')
            )[0]
            translated_names = translations.split('、')
            original_names = originals.split('、')
            if len(translated_names) != len(original_names):
                continue
            for original, translation in zip(original_names, translated_names):
                original = original.strip()
                translation = re.split('[／/]', translation)[0].strip()
                if (
                    original
                    and translation
                    and not re.search('[「」《》：:]', original + translation)
                ):
                    names.append((original, translation))
    return names


def _search_bangumi(query: str, traditional: bool) -> List[GlossaryWork]:
    response = requests.post(
        _BANGUMI_SEARCH_API,
        params={'limit': 20},
        json={'keyword': query, 'filter': {'type': _BANGUMI_BOOK_ANIME_GAME}},
        headers=_HEADERS,
        timeout=_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    convert = _chinese_converter(traditional)
    works: Dict[str, GlossaryWork] = {}
    for item in response.json()['data']:
        # Single volumes repeat the series with an incomplete cast.
        if re.search(r'\(\d+\)$', item['name']):
            continue
        # A manga and its anime share one title; the better match comes first.
        title = html.unescape(convert(item['name_cn']) or item['name'])
        works.setdefault(title, GlossaryWork(BANGUMI, str(item['id']), title))
    return list(works.values())


def _fetch_bangumi_names(
    subject_id: str,
    traditional: bool,
) -> List[Tuple[str, str]]:
    convert = _chinese_converter(traditional)
    names: List[Tuple[str, str]] = []
    offset, total = 0, 1
    while offset < total:
        data = _get_json(
            _BANGUMI_CHARACTERS_API.format(subject_id),
            params={'limit': _BANGUMI_PAGE_SIZE, 'offset': offset},
        )
        total = data['total']
        offset += _BANGUMI_PAGE_SIZE
        for item in data['data']:
            character = item['character']
            if character['nameCN']:
                names.append((
                    html.unescape(character['name']),
                    convert(html.unescape(character['nameCN'])),
                ))
    return names


def _chinese_converter(traditional: bool) -> Callable[[str], str]:
    """Return a converter for Bangumi's Simplified Chinese text."""
    if not traditional:
        return str
    import opencc

    return opencc.OpenCC('s2tw').convert
