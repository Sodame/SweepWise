"""SweepWise knowledge base and weather lookup as an MCP server.

Exposes only tools that need no account: product knowledge retrieval and current
weather. Account-scoped tools (usage reports) are not exposed until the server
authenticates callers; a model must never choose whose records it reads.
"""
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from agent.tools import core
from utils import weather_client
from utils.weather_client import WeatherError

INSTRUCTIONS = (
    'SweepWise answers robot-vacuum questions (choosing a robot, cleaning, maintenance, troubleshooting) '
    'from a curated bilingual knowledge base. Call search_knowledge before answering a product question, '
    'cite the returned source file names, and say so when nothing relevant is found instead of guessing. '
    'Call get_weather when advice depends on the user\'s local conditions.'
)

WEATHER_ERRORS = {
    'invalid_city': 'Give a city name, and the country if it is ambiguous.',
    'city_not_found': 'No matching city. Add the country or try the English city name.',
    'missing_key': 'The server has no WEATHERAPI_API_KEY configured.',
    'network_error': 'Could not reach WeatherAPI, or the request timed out. Try again later.',
    'invalid_response': 'WeatherAPI returned data that could not be read.',
    1006: 'No matching city. Add the country or try the English city name.',
    2006: 'The server\'s WeatherAPI key is invalid.',
    2007: 'The server\'s WeatherAPI monthly quota is used up.',
    2008: 'The server\'s WeatherAPI key has been disabled.',
    2009: 'The server\'s WeatherAPI plan cannot use this endpoint.',
}

mcp = FastMCP('sweepwise', instructions=INSTRUCTIONS)


def _json_result(text, structured):
    return CallToolResult(content=[TextContent(type='text', text=text)], structuredContent=structured)


@mcp.tool(title='Search the SweepWise knowledge base', annotations={'readOnlyHint': True, 'openWorldHint': False})
def search_knowledge(
    query: Annotated[str, Field(min_length=1, max_length=500, description='The question or keywords to look up.')],
    language: Annotated[Literal['en', 'zh'], Field(description='Which knowledge base to search: en (English) or zh (Chinese).')] = 'en',
) -> CallToolResult:
    """Search the robot-vacuum knowledge base (hybrid BM25 + vector retrieval, reranked) and return the
    top passages with their source files. Answer only from these passages and cite the file names."""
    try:
        result = core.search_knowledge(query.strip(), language, core.get_rag(language))
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    structured = {'found': result.found, 'language': language, 'sources': result.sources}
    if result.warning:
        structured['warning'] = 'The reranker was unavailable; results use hybrid retrieval ranking only.'
    return _json_result(result.text, structured)


@mcp.tool(title='Current weather', annotations={'readOnlyHint': True, 'openWorldHint': True})
def get_weather(
    city: Annotated[str, Field(max_length=120, description='City name. Leave empty when location_id is given.')] = '',
    country: Annotated[str, Field(max_length=80, description='Full English country name, to pick between same-named cities.')] = '',
    location_id: Annotated[int | None, Field(description='A location_id from an earlier get_weather candidate list.')] = None,
) -> CallToolResult:
    """Get current weather from WeatherAPI.com. If several places share the city name, this returns
    needs_clarification with candidates: ask the user which one, then call again with its location_id.
    Never pick a candidate the user has not confirmed."""
    try:
        if location_id is not None:
            data = weather_client.current_weather_by_id(location_id, lang='en')
        else:
            matches = weather_client.search_locations(core.validate_city(city), lang='en')
            selected, candidates = core.pick_city(matches, country)
            if selected is None:
                payload = core.clarification(candidates)
                payload['message'] = ('Several places match. Ask the user which one they mean, '
                                      'then call get_weather again with that location_id.')
                return _json_result(payload['message'], payload)
            data = weather_client.current_weather(selected['lat'], selected['lon'], lang='en')
    except WeatherError as exc:
        raise ToolError(WEATHER_ERRORS.get(exc.code, 'The weather service is unavailable. Try again later.')) from None
    location, weather = data['location'], data['weather']
    place = ', '.join(str(part) for part in (location.get('name'), location.get('region'), location.get('country')) if part)
    text = (f"{place}: {weather.get('condition')}, {weather.get('temperature_c')} °C, humidity "
            f"{weather.get('humidity_percent')}%, wind {weather.get('wind_kph')} km/h "
            f"(updated {weather.get('last_updated')} local time, source WeatherAPI.com).")
    return _json_result(text, data)
