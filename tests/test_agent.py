"""Exercise the real LangChain graph, tool runtime and middleware without API calls."""
import unittest
import os
from unittest.mock import patch, Mock
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.documents import Document


class ScriptedModel(BaseChatModel):
    @property
    def _llm_type(self):
        return 'test-script'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        tool_results = [message for message in messages if isinstance(message, ToolMessage)]
        if tool_results and tool_results[0].content != 'actual-account':
            raise AssertionError('Agent received a wrong account identity')
        calls = [('get_user_id', {}), ('rag_summarize', {'query': '滚刷清理'})]
        index = len(tool_results)
        message = AIMessage(content='已检索资料：定期清理滚刷。') if index >= len(calls) else AIMessage(content='', tool_calls=[{'name': calls[index][0], 'args': calls[index][1], 'id': f'call{index}', 'type': 'tool_call'}])
        return ChatResult(generations=[ChatGeneration(message=message)])


class AgentTests(unittest.TestCase):
    def test_real_graph_tools_identity_sources_and_final_text(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.react_agent import ReactAgent
            from agent.tools import agent_tools
            from rag.rag_service import RagSummarizeService
        docs = [Document(page_content='定期清理滚刷', metadata={'source': 'maintenance.txt'})]
        # No model provider/embedding requests: only graph execution is real.
        rag = Mock()
        rag.retrieve.return_value = (docs, '')
        rag.sources = RagSummarizeService.sources
        rag.context = RagSummarizeService.context
        with patch('agent.react_agent.chat_model', ScriptedModel()), patch.object(agent_tools, 'get_rag', return_value=rag):
            events = list(ReactAgent().stream([{'role': 'user', 'content': '我的滚刷怎么清理'}], {'id': 'actual-account', 'username': 'test'}))
        self.assertEqual(''.join(e['content'] for e in events if e['type'] == 'token'), '已检索资料：定期清理滚刷。')
        self.assertTrue(any(e.get('name') == 'get_user_id' for e in events))
        self.assertEqual(events[-1]['sources'][0]['title'], 'maintenance.txt')
        self.assertNotIn('runtime', agent_tools.get_user_id.tool_call_schema.model_fields)
        self.assertNotIn('runtime', agent_tools.rag_summarize.tool_call_schema.model_fields)

    def test_external_record_tool_cannot_choose_an_account(self):
        from types import SimpleNamespace
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.tools import agent_tools
        with patch.object(agent_tools, 'load_usage_records') as loader:
            result = agent_tools.fetch_external_data.func(SimpleNamespace(context={'user_id': '1001'}))
        self.assertIn('尚未分配', result)
        loader.assert_not_called()
        self.assertEqual(set(agent_tools.fetch_external_data.tool_call_schema.model_fields), {'month'})


if __name__ == '__main__':
    unittest.main()
