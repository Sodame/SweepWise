"""Application tests run offline with fake credentials.

`backend.main` and `model.factory` call `load_dotenv()` on import. python-dotenv
does not override variables that already exist, so setting placeholders here,
before any test module imports the app, keeps a developer's real `.env` keys
out of the test process.
"""
import os
import socket

import pytest

os.environ['DASHSCOPE_API_KEY'] = 'unit-test-placeholder'
os.environ['WEATHERAPI_API_KEY'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
for key in ('OPENAI_API_KEY', 'LANGSMITH_API_KEY'):
    os.environ.pop(key, None)


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    original_connect = socket.socket.connect

    def blocked(*args, **kwargs):
        raise AssertionError('Network access is prohibited in offline application tests')

    def guarded_connect(sock, address):
        # Windows asyncio implements its internal socketpair via loopback TCP.
        if isinstance(address, tuple) and address[0] in ('127.0.0.1', '::1'):
            return original_connect(sock, address)
        return blocked()

    monkeypatch.setattr(socket.socket, 'connect', guarded_connect)
    monkeypatch.setattr(socket, 'create_connection', blocked)
