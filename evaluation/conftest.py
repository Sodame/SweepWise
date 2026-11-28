"""Evaluation tests run without external services or application initialization."""
import os
import socket

import pytest

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
os.environ['DEEPEVAL_TELEMETRY_OPT_OUT'] = '1'
os.environ['DEEPEVAL_DISABLE_DOTENV'] = '1'
os.environ['CONFIDENT_TRACE_INTERNAL'] = 'false'
for key in ('OPENAI_API_KEY', 'DASHSCOPE_API_KEY', 'WEATHERAPI_API_KEY', 'LANGSMITH_API_KEY',
            'DEEPEVAL_JUDGE_API_KEY', 'CONFIDENT_API_KEY'):
    os.environ.pop(key, None)


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    original_connect = socket.socket.connect
    def blocked(*args, **kwargs):
        raise AssertionError('Network access is prohibited in offline evaluation tests')
    def guarded_connect(sock, address):
        # Windows asyncio implements its internal socketpair via loopback TCP.
        if isinstance(address, tuple) and address[0] in ('127.0.0.1', '::1'):
            return original_connect(sock, address)
        return blocked()
    monkeypatch.setattr(socket.socket, 'connect', guarded_connect)
    monkeypatch.setattr(socket, 'create_connection', blocked)
