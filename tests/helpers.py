"""Shared fakes for DashScope/Tongyi streaming responses used across agent tests."""
from model.tongyi_stream import StreamingChatTongyi


def response(calls=None, content='', finish='null'):
    message = {'role': 'assistant', 'content': content}
    if calls is not None:
        message['tool_calls'] = calls
    return {'status_code': 200, 'request_id': 'test', 'usage': {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2},
            'output': {'choices': [{'finish_reason': finish, 'message': message}]}}


def call(index, arguments, name=None, identity=None):
    function = {'arguments': arguments}
    if name is not None:
        function['name'] = name
    result = {'index': index, 'function': function, 'type': 'function'}
    if identity is not None:
        result['id'] = identity
    return result


def model_with_client(client):
    model = StreamingChatTongyi(model='qwen3-max', dashscope_api_key='unit-test-placeholder', streaming=True)
    # ChatTongyi's constructor overwrites a supplied client during validation.
    model.client = client
    return model
