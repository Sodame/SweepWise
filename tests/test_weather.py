import io
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from agent.tools import weather_tools
from utils import weather_client

SYDNEY = {'id': 1, 'name': 'Sydney', 'region': 'New South Wales', 'country': 'Australia', 'lat': -33.87, 'lon': 151.21}
CANADA = {'id': 2, 'name': 'Sydney', 'region': 'Nova Scotia', 'country': 'Canada', 'lat': 46.14, 'lon': -60.19}
WEATHER = {'source': 'WeatherAPI.com', 'location': SYDNEY, 'weather': {'temperature_c': 18}}


class WeatherToolTests(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(context={})
        self.search = patch.object(weather_tools, 'search_locations', return_value=[SYDNEY, CANADA]).start()
        self.current = patch.object(weather_tools, 'current_weather', return_value=WEATHER).start()
        self.addCleanup(patch.stopall)

    def test_ambiguous_city_requires_selection_then_uses_coordinates(self):
        result = json.loads(weather_tools.get_weather.func(self.runtime, city='Sydney'))
        self.assertTrue(result['needs_clarification'])
        self.current.assert_not_called()
        selected = json.loads(weather_tools.get_weather.func(self.runtime, location_id=2))
        self.current.assert_called_once_with(46.14, -60.19)
        self.assertEqual(selected['source'], 'WeatherAPI.com')

    def test_country_filter_and_unknown_country_never_choose_first(self):
        weather_tools.get_weather.func(self.runtime, city='Sydney', country='Australia')
        self.current.assert_called_once_with(-33.87, 151.21)
        result = json.loads(weather_tools.get_weather.func(self.runtime, city='Sydney', country='United Kingdom'))
        self.assertTrue(result['needs_clarification'])
        self.assertEqual(self.current.call_count, 1)

    def test_browser_location_reuses_current_response_within_request(self):
        self.runtime.context['browser_location'] = {'latitude': -33.87, 'longitude': 151.21, 'captured_at': time.time()}
        location = json.loads(weather_tools.get_user_location.func(self.runtime))
        weather = json.loads(weather_tools.get_weather.func(self.runtime))
        self.assertEqual(location['location']['country'], 'Australia')
        self.assertEqual(weather['weather']['temperature_c'], 18)
        self.current.assert_called_once_with(-33.87, 151.21)
        self.search.assert_not_called()

    def test_missing_expired_and_future_locations_do_not_call_provider(self):
        self.assertEqual(json.loads(weather_tools.get_user_location.func(self.runtime))['code'], 'location_required')
        for captured_at in (time.time() - 301, time.time() + 120):
            self.runtime.context['browser_location'] = {'latitude': 0, 'longitude': 0, 'captured_at': captured_at}
            self.assertEqual(json.loads(weather_tools.get_weather.func(self.runtime))['code'], 'location_expired')
        self.current.assert_not_called()

    def test_candidate_ids_are_scoped_to_current_request(self):
        weather_tools.get_weather.func(self.runtime, city='Sydney')
        other = SimpleNamespace(context={})
        self.assertEqual(json.loads(weather_tools.get_weather.func(other, location_id=1))['code'], 'invalid_location_id')
        self.current.assert_not_called()

    def test_no_results_and_special_query_inputs(self):
        self.search.return_value = []
        self.assertEqual(json.loads(weather_tools.get_weather.func(self.runtime, city='unknown'))['code'], 'city_not_found')
        for query in ('auto:ip', '8.8.8.8', '-33.87,151.21', 'id:1'):
            self.assertEqual(json.loads(weather_tools.get_weather.func(self.runtime, city=query))['code'], 'invalid_city')
        self.assertEqual(self.search.call_count, 1)

    def test_runtime_is_not_visible_to_model_and_errors_are_readable(self):
        self.assertNotIn('runtime', weather_tools.get_weather.tool_call_schema.model_fields)
        self.assertEqual(weather_tools.get_user_location.tool_call_schema.model_fields, {})
        self.search.side_effect = weather_client.WeatherError(2007, '本月额度已用完')
        result = json.loads(weather_tools.get_weather.func(self.runtime, city='Sydney'))
        self.assertEqual(result['code'], 2007)
        self.assertIn('额度', result['error'])


class WeatherClientTests(unittest.TestCase):
    def setUp(self):
        self.key = 'unit-test-secret-do-not-leak'
        patch.dict(os.environ, {'WEATHERAPI_API_KEY': self.key}).start()
        self.http = patch.object(weather_client, 'urlopen').start()
        self.addCleanup(patch.stopall)

    def test_missing_key_does_not_send_request(self):
        with patch.dict(os.environ, {'WEATHERAPI_API_KEY': ''}):
            with self.assertRaises(weather_client.WeatherError) as caught:
                weather_client.search_locations('Sydney')
        self.assertEqual(caught.exception.code, 'missing_key')
        self.http.assert_not_called()

    def test_http_provider_errors_are_distinct_and_never_leak_key(self):
        for code in (1006, 2006, 2007, 2008, 2009):
            body = io.BytesIO(json.dumps({'error': {'code': code, 'message': self.key}}).encode())
            self.http.side_effect = HTTPError('https://api.weatherapi.com/?key=' + self.key, 403, self.key, {}, body)
            with self.assertRaises(weather_client.WeatherError) as caught:
                weather_client.search_locations('Sydney')
            self.assertEqual(caught.exception.code, code)
            self.assertNotIn(self.key, str(caught.exception))

    def test_transport_and_malformed_response_errors(self):
        for error in (TimeoutError(self.key), URLError(self.key)):
            self.http.side_effect = error
            with self.assertRaises(weather_client.WeatherError) as caught:
                weather_client.search_locations('Sydney')
            self.assertEqual(caught.exception.code, 'network_error')
            self.assertNotIn(self.key, str(caught.exception))
        self.http.side_effect = None
        self.http.return_value = io.BytesIO(b'not JSON')
        with self.assertRaises(weather_client.WeatherError) as caught:
            weather_client.search_locations('Sydney')
        self.assertEqual(caught.exception.code, 'invalid_response')

    def test_weather_units_and_updated_time_are_preserved(self):
        response = {'location': {'name': 'Sydney', 'country': 'Australia', 'tz_id': 'Australia/Sydney'},
                    'current': {'condition': {'text': '晴'}, 'temp_c': 18, 'wind_kph': 14,
                                'last_updated': '2026-09-13 10:00'}}
        self.http.return_value = io.BytesIO(json.dumps(response).encode())
        weather = weather_client.current_weather(-33.87, 151.21)
        self.assertEqual(weather['weather']['wind_kph'], 14)
        self.assertEqual(weather['weather']['last_updated'], '2026-09-13 10:00')
        self.assertIn('lang=zh', self.http.call_args.args[0])
        self.assertNotIn('auto', self.http.call_args.args[0])
