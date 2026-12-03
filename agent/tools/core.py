"""Framework-independent tool logic shared by the LangChain agent and the MCP server.

Nothing here reads LangChain runtime context or MCP request state: every input is
an explicit argument, so each adapter decides where identity, language and
location come from.
"""
import threading
from dataclasses import dataclass, field

from rag.rag_service import RagSummarizeService
from utils.weather_client import WeatherError

LANGUAGES = ('zh', 'en')
NO_MATCH = {
    'en': 'No matching information in the English knowledge base. Tell the user honestly; do not invent an answer.',
    'zh': '知识库未找到相关资料，请如实告知用户，不要编造。',
}
CLARIFY_MESSAGE = '请根据用户已明确提供的国家/地区选择候选 ID；仍无法唯一确定时先询问用户，不得直接取第一项。'

_rag = {}
_rag_lock = threading.Lock()


def get_rag(language='zh'):
    """One retrieval service per language, created once and shared across threads."""
    if language not in LANGUAGES:
        raise ValueError('Unsupported knowledge language')
    with _rag_lock:
        if language not in _rag:
            _rag[language] = RagSummarizeService(language)
        return _rag[language]


@dataclass
class KnowledgeResult:
    text: str
    sources: list = field(default_factory=list)
    warning: str = ''

    @property
    def found(self):
        return bool(self.sources)


def search_knowledge(query, language, rag):
    """Retrieve, rerank and format passages from one language's knowledge base."""
    docs, warning = rag.retrieve(query)
    if not docs:
        return KnowledgeResult(NO_MATCH[language], [], warning)
    return KnowledgeResult(rag.context(docs, language=language), rag.sources(docs), warning)


def validate_city(city):
    city = (city or '').strip()
    if len(city) > 120 or ':' in city or not any(character.isalpha() for character in city):
        raise WeatherError('invalid_city', '请提供城市名称和国家；当前位置请使用浏览器定位按钮。')
    return city


def pick_city(matches, country=''):
    """Return (selected, candidates). Never guesses between same-named places."""
    if not matches:
        raise WeatherError('city_not_found', '未找到对应城市，请补充国家或尝试英文城市名。')
    country = (country or '').strip().casefold()
    filtered = [item for item in matches if str(item.get('country') or '').casefold() == country] if country else matches
    if len(filtered) == 1:
        return filtered[0], []
    return None, filtered or matches


def clarification(candidates):
    return {'source': 'WeatherAPI.com', 'needs_clarification': True, 'message': CLARIFY_MESSAGE,
            'candidates': [{**item, 'location_id': item['id']} for item in candidates]}
