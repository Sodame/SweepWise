"""Run the SweepWise MCP server: stdio by default, or Streamable HTTP with --http."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(prog='python -m mcp_server', description=__doc__)
    parser.add_argument('--http', action='store_true', help='serve Streamable HTTP instead of stdio')
    parser.add_argument('--host', default='127.0.0.1', help='HTTP bind address (default: localhost only)')
    parser.add_argument('--port', type=int, default=8030, help='HTTP port (default: 8030)')
    args = parser.parse_args()

    # Config, prompts and the knowledge stores use paths relative to the project root,
    # and MCP clients start servers from arbitrary working directories.
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from mcp_server.server import mcp

    if args.http:
        mcp.settings.host, mcp.settings.port = args.host, args.port
        mcp.run(transport='streamable-http')
    else:
        mcp.run()


if __name__ == '__main__':
    main()
