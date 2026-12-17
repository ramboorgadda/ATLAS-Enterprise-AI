import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import graph


class RetrieveTests(unittest.TestCase):
    def test_filters_hits_using_configured_relevance(self):
        principal = SimpleNamespace(tenant='tenant', groups=('team',), subject='user')
        hits = [
            {'score': 0.6, 'metadata': {'title': 'Relevant', 'text': 'Relevant text'}},
            {'score': 0.5, 'metadata': {'title': 'At threshold'}},
            {'score': 0.4, 'metadata': {'title': 'Below threshold'}},
        ]
        with patch.object(graph, 'settings', return_value=SimpleNamespace(min_relevance=0.5)), \
             patch.object(graph, 'embed', return_value=[0.1]), \
             patch.object(graph, 'search', return_value=hits):
            result = graph.retrieve({'principal': principal, 'question': 'Question', 'history': []})

        self.assertEqual(result['passages'], hits[:1])
        self.assertEqual(result['sources'][0]['title'], 'Relevant')


if __name__ == '__main__':
    unittest.main()
