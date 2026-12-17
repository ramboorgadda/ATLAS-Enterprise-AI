import io
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app import aws, vector
from worker import ingest


class IngestionTests(unittest.TestCase):
    def test_embedding_reads_bedrock_response_body(self):
        bedrock = MagicMock()
        bedrock.invoke_model.return_value = {'body': io.BytesIO(b'{"embedding": [0.1, 0.2]}')}
        config = SimpleNamespace(embed_dim=2, bedrock_embed_model='model')
        with patch.object(aws, 'settings', return_value=config), \
             patch.object(aws, 'client', return_value=bedrock):
            self.assertEqual(aws.embed('test'), [0.1, 0.2])

    def test_ingestion_uses_configured_bucket_and_tenant_namespace(self):
        doc = {
            'id': 'doc-1', 'status': 'pending', 'current_version': 1,
            'tenant_id': 'tenant-1', 'title': 'Document', 'owner_sub': 'user',
            'allowed_groups': ['workspace'],
        }
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = doc

        @contextmanager
        def connection():
            yield conn

        s3 = MagicMock()
        s3.get_object.return_value = {'ContentLength': 4, 'Body': io.BytesIO(b'text')}
        config = SimpleNamespace(s3_bucket='documents', max_upload_bytes=100)
        with patch.object(ingest, 'settings', return_value=config), \
             patch.object(ingest, 'connection', connection), \
             patch.object(ingest, 'client', return_value=s3), \
             patch.object(ingest, 'embed', return_value=[0.1]), \
             patch.object(ingest, 'upsert') as upsert:
            ingest.process_s3_key('example.txt')

        s3.get_object.assert_called_once_with(Bucket='documents', Key='example.txt')
        self.assertEqual(upsert.call_args.args[0], 'tenant-1')
        self.assertEqual(upsert.call_args.args[1][0]['metadata']['text'], 'text')
        self.assertTrue(any("status='ready'" in call.args[0] for call in conn.execute.call_args_list))

    def test_existing_index_is_checked_and_opened(self):
        config = SimpleNamespace(
            pinecone_api_key='key', pinecone_index_name='index', embed_dim=1024,
            pinecone_ready_timeout=1,
        )
        index_info = SimpleNamespace(dimension=1024, metric='cosine', status={'ready': True})
        pc = MagicMock()
        pc.describe_index.return_value = index_info
        vector.index.cache_clear()
        self.addCleanup(vector.index.cache_clear)
        with patch.object(vector, 'settings', return_value=config), \
             patch.object(vector, 'Pinecone', return_value=pc):
            self.assertIs(vector.index(), pc.Index.return_value)
        pc.Index.assert_called_once_with('index')


if __name__ == '__main__':
    unittest.main()
