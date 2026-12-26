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

    def test_deduplicates_passages_before_applying_five_hit_limit(self):
        principal = SimpleNamespace(tenant='tenant', groups=('team',), subject='user')
        hits = [
            {'score': 0.9, 'metadata': {'title': 'First', 'text': 'Same text'}},
            {'score': 0.8, 'metadata': {'title': 'Duplicate', 'text': 'Same  text'}},
        ] + [
            {'score': 0.7, 'metadata': {'title': str(i), 'text': f'Distinct {i}'}}
            for i in range(5)
        ]
        with patch.object(graph, 'settings', return_value=SimpleNamespace(min_relevance=0.5)), \
             patch.object(graph, 'embed', return_value=[0.1]), \
             patch.object(graph, 'search', return_value=hits) as search:
            result = graph.retrieve({'principal': principal, 'question': 'Question', 'history': []})

        search.assert_called_once_with('tenant', [0.1], ('team',), 'user', limit=20)
        self.assertEqual(result['passages'], [hits[0], *hits[2:6]])
        self.assertEqual([source['index'] for source in result['sources']], [1, 2, 3, 4, 5])
        self.assertEqual(result['sources'][0]['title'], 'First')


if __name__ == '__main__':
    unittest.main()
