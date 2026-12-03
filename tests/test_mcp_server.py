"""Drive the MCP server through a real in-memory MCP client session, offline."""
import asyncio
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from mcp.shared.memory import create_connected_server_and_client_session

from agent.tools import core
from mcp_server import server
from rag.rag_service import RagSummarizeService
from utils.weather_client import WeatherError

SYDNEY_AU = {'id': 1, 'name': 'Sydney', 'region': 'New South Wales', 'country': 'Australia', 'lat': -33.88, 'lon': 151.22}
SYDNEY_CA = {'id': 2, 'name': 'Sydney', 'region': 'Nova Scotia', 'country': 'Canada', 'lat': 46.15, 'lon': -60.18}
WEATHER = {'source': 'WeatherAPI.com',
           'location': {'name': 'Sydney', 'region': 'New South Wales', 'country': 'Australia'},
           'weather': {'condition': 'Sunny', 'temperature_c': 24.0, 'humidity_percent': 60,
                       'wind_kph': 11.2, 'last_updated': '2026-12-03 10:00'}}


def call(name, arguments):
    async def run():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as client:
            return await client.call_tool(name, arguments)
    return asyncio.run(run())


def list_tools():
    async def run():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as client:
            return (await client.list_tools()).tools
    return asyncio.run(run())


def fake_rag(docs, warning=''):
    rag = Mock()
    rag.retrieve.return_value = (docs, warning)
    rag.sources = RagSummarizeService.sources
    rag.context = RagSummarizeService.context
    return rag


class ToolListTests(unittest.TestCase):
    def test_only_account_free_tools_are_exposed(self):
        tools = {tool.name: tool for tool in list_tools()}
        self.assertEqual(set(tools), {'search_knowledge', 'get_weather'})
        for tool in tools.values():
            properties = tool.inputSchema.get('properties', {})
            self.assertFalse({'user_id', 'report_user_id', 'username'} & set(properties))
            self.assertTrue(tool.annotations.readOnlyHint)
        self.assertEqual(tools['search_knowledge'].inputSchema['properties']['language']['enum'], ['en', 'zh'])


class SearchKnowledgeTests(unittest.TestCase):
    def test_returns_passages_and_structured_sources(self):
        doc = Document(page_content='Use a degreasing solution.', metadata={'source': 'data/en/faq.txt', 'language': 'en', 'rerank_score': 0.9})
        rag = fake_rag([doc])
        with patch.object(core, 'get_rag', return_value=rag) as get_rag:
            result = call('search_knowledge', {'query': 'kitchen grease'})
        get_rag.assert_called_once_with('en')
        rag.retrieve.assert_called_once_with('kitchen grease')
        self.assertFalse(result.isError)
        self.assertIn('[Source 1: faq.txt]', result.content[0].text)
        self.assertTrue(result.structuredContent['found'])
        self.assertEqual(result.structuredContent['sources'][0]['title'], 'faq.txt')
        self.assertNotIn('warning', result.structuredContent)

    def test_no_match_says_so_instead_of_guessing(self):
        with patch.object(core, 'get_rag', return_value=fake_rag([])):
            result = call('search_knowledge', {'query': 'warp drive', 'language': 'en'})
        self.assertFalse(result.structuredContent['found'])
        self.assertIn('do not invent', result.content[0].text)

    def test_reranker_fallback_is_reported(self):
        doc = Document(page_content='滚刷清理', metadata={'source': 'zh.txt'})
        with patch.object(core, 'get_rag', return_value=fake_rag([doc], 'BGE 重排序暂不可用')):
            result = call('search_knowledge', {'query': '滚刷', 'language': 'zh'})
        self.assertIn('reranker was unavailable', result.structuredContent['warning'])

    def test_rejects_unknown_language(self):
        with patch.object(core, 'get_rag') as get_rag:
            result = call('search_knowledge', {'query': 'filter', 'language': 'fr'})
        self.assertTrue(result.isError)
        get_rag.assert_not_called()


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.search = patch.object(server.weather_client, 'search_locations', return_value=[SYDNEY_AU, SYDNEY_CA]).start()
        self.current = patch.object(server.weather_client, 'current_weather', return_value=WEATHER).start()
        self.by_id = patch.object(server.weather_client, 'current_weather_by_id', return_value=WEATHER).start()
        self.addCleanup(patch.stopall)

    def test_same_named_cities_need_clarification(self):
        result = call('get_weather', {'city': 'Sydney'})
        self.assertFalse(result.isError)
        self.assertTrue(result.structuredContent['needs_clarification'])
        self.assertEqual([c['location_id'] for c in result.structuredContent['candidates']], [1, 2])
        self.current.assert_not_called()

    def test_country_selects_one_city(self):
        result = call('get_weather', {'city': 'Sydney', 'country': 'Australia'})
        self.current.assert_called_once_with(-33.88, 151.22, lang='en')
        self.assertIn('Sydney, New South Wales, Australia: Sunny, 24.0 °C', result.content[0].text)
        self.assertEqual(result.structuredContent['source'], 'WeatherAPI.com')

    def test_location_id_is_looked_up_without_server_state(self):
        call('get_weather', {'location_id': 2})
        self.by_id.assert_called_once_with(2, lang='en')
        self.search.assert_not_called()

    def test_provider_errors_are_tool_errors_in_english(self):
        self.search.side_effect = WeatherError('missing_key', '后端未配置 WEATHERAPI_API_KEY。')
        result = call('get_weather', {'city': 'Sydney'})
        self.assertTrue(result.isError)
        self.assertIn('no WEATHERAPI_API_KEY', result.content[0].text)

    def test_invalid_city_is_rejected_before_any_request(self):
        result = call('get_weather', {'city': '12345'})
        self.assertTrue(result.isError)
        self.search.assert_not_called()


if __name__ == '__main__':
    unittest.main()
