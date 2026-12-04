import secrets
import unittest
import app as web


class ChatTests(unittest.TestCase):
    def test_account_history_and_fresh_dataset(self):
        client = web.app.test_client()
        credentials = {'login_id': 'test-' + secrets.token_hex(6) + '@example.com', 'password': secrets.token_urlsafe(18)}
        self.assertEqual(client.post('/api/account', json={'action': 'register', **credentials}).status_code, 200)
        original = client.post('/api/sample').get_json()
        first = original['chats'][0]
        with client.session_transaction() as session:
            data = web.datasets[session['dataset']]
        data['responses'] = [{'question': 'First question', 'result': {'answer': 'Answer'}, 'trace': []}]
        self.assertEqual(client.post('/api/chats', json={'action': 'select', 'id': first['id'],
                         'dataset_id': first['dataset_id']}).status_code, 200)
        fresh = client.post('/api/chats', json={'action': 'new'}).get_json()
        self.assertNotIn('name', fresh)
        self.assertEqual(fresh['chats'][0]['title'], 'First question')
        second = web.app.test_client()
        self.assertEqual(second.get('/api/dataset').status_code, 401)
        self.assertEqual(second.post('/api/account', json={'action': 'login', **credentials}).status_code, 200)
        self.assertEqual(second.get('/api/dataset').get_json()['chats'], fresh['chats'])
        restored = second.post('/api/chats', json={'action': 'select', 'id': first['id'],
                               'dataset_id': first['dataset_id']}).get_json()
        self.assertEqual(restored['conversation'][0]['question'], 'First question')
        self.assertEqual(restored['profile']['rows'], 180)
        second.post('/api/cancel', json={'run_id': 'stop-test'})
        cancelled = second.post('/api/chat', json={'question': 'Stop me', 'run_id': 'stop-test'},
                                headers={'Accept': 'application/x-ndjson'})
        self.assertIn(b'"type": "stopped"', cancelled.data)
        self.assertEqual(len(second.get('/api/dataset').get_json()['conversation']), 1)
        cleared = second.post('/api/chats', json={'action': 'clear'}).get_json()
        self.assertEqual(cleared['conversation'], [])
        self.assertEqual(cleared['profile']['rows'], 180)
