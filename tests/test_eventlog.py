import unittest
from eventlog import EventLog

class LogTest(unittest.TestCase):
    def test_bounded_cursor_and_secret_redaction(self):
        log=EventLog(capacity=3,secret='example-secret')
        for i in range(5):log.add('TRAIN','node',f'{i} example-secret')
        data=log.read(0);self.assertEqual([x['id'] for x in data['events']],[3,4,5]);self.assertEqual(data['dropped'],2)
        self.assertNotIn('example-secret',str(data));self.assertIn('[redacted]',data['events'][0]['message'])
        self.assertEqual(log.read(4)['cursor'],5);self.assertFalse(log.read(5)['events']);self.assertTrue(log.read(99)['reset'])
        with self.assertRaises(ValueError):log.read(-1)
