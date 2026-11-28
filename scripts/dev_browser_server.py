"""Only for local browser QA; production always uses the real Agent."""
import time
from pathlib import Path
from backend.main import create_app


class BrowserEngine:
    def stream(self, messages, user):
        yield {'type': 'tool', 'name': 'rag_summarize', 'message': '正在检索'}
        for text in ['可以从以下几个方面排查：\n\n', '1. **清理滚刷**：取下滚刷，清除缠绕的毛发。\n', '2. **检查滤网**：清理后充分晾干，再装回机器。\n', '3. **检查充电座**：保证周围空间充足。\n\n', '如果问题仍然存在，建议联系售后检查。']:
            time.sleep(0.15)
            yield {'type': 'token', 'content': text}
        yield {'type': 'sources', 'sources': [{'title': '维护保养.txt', 'preview': '滚刷、边刷和滤网需要定期检查和清理。', 'rerank_score': 4.2}]}


app = create_app(Path(__file__).resolve().parents[1] / '.qa/browser.sqlite3', BrowserEngine)
