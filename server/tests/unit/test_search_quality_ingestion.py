from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.features.rag.components.generation import GenerationComponent
from kumc_agent.features.rag.service import RagService
from kumc_agent.infra.indexing.chunking import _load_drive_metadata, _build_base_metadata, _strip_chunk_metadata
from kumc_agent.infra.indexing.event_metadata import infer_event_metadata
from kumc_agent.infra.loaders import google_drive_impl as drive
from tests.unit.test_material_search_matching import _rag_config


class SearchQualityIngestionTests(unittest.TestCase):
    def test_unavailable_ocr_replaces_stale_body_and_retries_after_backend_recovers(self):
        file = drive.DriveFile('pdf', '画像.pdf', drive.DRIVE_PDF_MIME, '2026/画像.pdf', '2026-10-31')
        with tempfile.TemporaryDirectory() as tmp:
            docs, sheets = Path(tmp)/'docs', Path(tmp)/'sheets'
            docs.mkdir()
            path = docs / drive._build_output_filename(file, extension='.md')
            path.write_text('STALE BODY')
            drive._write_drive_metadata(path, replace(file, modified_time='2025-01-01'))
            with (patch.object(drive, '_build_google_credentials', return_value=object()),
                  patch.object(drive, '_build_drive_service', return_value=object()),
                  patch.object(drive, '_list_drive_files', return_value=[file]),
                  patch.object(drive, '_download_file_bytes', return_value=b'pdf'),
                  patch.object(drive, '_extract_pdf_text', side_effect=drive.PdfOcrUnavailableError('missing'))):
                drive.download_drive_markdown(drive_folder_id='folder', docs_dir=docs,
                    sheets_dir=sheets, google_application_credentials='', pdf_ocr_model_path='',
                    metadata_cards_enabled=True, update_existing=True)
            self.assertNotIn('STALE BODY', path.read_text())
            self.assertEqual(_load_drive_metadata(path)['extraction_status'], 'ocr_unavailable')
            with (patch.object(drive, '_build_google_credentials', return_value=object()),
                  patch.object(drive, '_build_drive_service', return_value=object()),
                  patch.object(drive, '_list_drive_files', return_value=[file]),
                  patch.object(drive, '_download_file_bytes', return_value=b'pdf'),
                  patch.object(drive, '_extract_pdf_text', return_value='RECOVERED BODY') as extract):
                drive.download_drive_markdown(drive_folder_id='folder', docs_dir=docs,
                    sheets_dir=sheets, google_application_credentials='', pdf_ocr_model_path='',
                    metadata_cards_enabled=True, update_existing=True)
            extract.assert_called_once()
            self.assertEqual(path.read_text(), 'RECOVERED BODY')

    def test_pdf_network_and_parse_errors_still_abort_with_metadata_cards_enabled(self):
        file = drive.DriveFile('pdf', '画像.pdf', drive.DRIVE_PDF_MIME, '2026/画像.pdf', '2026-10-31')
        for target in ('_download_file_bytes', '_extract_pdf_text'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                with (patch.object(drive, '_build_google_credentials', return_value=object()),
                      patch.object(drive, '_build_drive_service', return_value=object()),
                      patch.object(drive, '_list_drive_files', return_value=[file]),
                      patch.object(drive, '_download_file_bytes', return_value=b'pdf'),
                      patch.object(drive, target, side_effect=RuntimeError('invalid'))):
                    with self.assertRaisesRegex(RuntimeError, 'refresh failed'):
                        drive.download_drive_markdown(drive_folder_id='folder', docs_dir=Path(tmp)/'docs',
                            sheets_dir=Path(tmp)/'sheets', google_application_credentials='', pdf_ocr_model_path='',
                            metadata_cards_enabled=True)

    def test_image_html_and_empty_doc_remain_discoverable_without_claiming_content(self):
        files = [drive.DriveFile(str(i), name, mime, '2025/25NF/'+name, '2026-10-29T00:00:00Z',
                                 f'https://drive.google.com/file/d/{i}/view', ('folder',))
                 for i, (name, mime) in enumerate([
                     ('会場図.png', 'image/png'), ('編集リンク.html', 'text/html'),
                     ('本文未抽出', drive.DRIVE_DOC_MIME)])]
        with tempfile.TemporaryDirectory() as tmp:
            docs, sheets = Path(tmp)/'docs', Path(tmp)/'sheets'
            with (patch.object(drive, '_build_google_credentials', return_value=object()),
                  patch.object(drive, '_build_drive_service', return_value=object()),
                  patch.object(drive, '_list_drive_files', return_value=files),
                  patch.object(drive, '_download_export_bytes', return_value=b''),
                  patch.object(drive, '_download_file_bytes', return_value=b'<a href="https://www.canva.com/design/example/edit">edit</a>') as binary):
                count = drive.download_drive_markdown(drive_folder_id='folder', docs_dir=docs,
                    sheets_dir=sheets, google_application_credentials='', pdf_ocr_model_path='',
                    metadata_cards_enabled=True, sync_deleted=True)
            self.assertEqual(count, (3, 0))
            binary.assert_called_once()
            statuses = set()
            for path in docs.glob('*.md'):
                metadata = _load_drive_metadata(path)
                statuses.add(metadata['extraction_status'])
                self.assertEqual(metadata['access_scope']['visibility'], 'allowed_guilds')
                base = _build_base_metadata(source_file_name=path.name, source_type='docs',
                    drive_metadata=metadata, fallback_drive_file_id=None)
                clean = _strip_chunk_metadata(base)
                self.assertEqual(clean['event_year'], 2025)
                self.assertEqual(clean['drive_parent_ids'], ['folder'])
                self.assertTrue(clean['drive_web_view_link'])
                context = GenerationComponent._chunk_to_context(object(), Chunk('id','doc',path.read_text(),0,clean))
                self.assertIn('本文未確認', context)
                self.assertIn('開催日ではない', context)
            self.assertEqual(statuses, {'image_not_extracted','reference_links_only','empty_extraction'})

    def test_year_conflicts_and_non_event_dates_are_not_resolved_by_recency(self):
        metadata = infer_event_metadata(name='2025NFビラ.pdf', path='アーカイブ/2024/24NF/2025NFビラ.pdf')
        self.assertEqual(metadata['event_year_candidates'], [2024, 2025])
        self.assertEqual(metadata['event_year_status'], 'conflict')
        self.assertNotIn('event_year', metadata)
        self.assertEqual(infer_event_metadata(name='info 2025', path='2026'), {'event_year_status':'unknown'})
        self.assertEqual(infer_event_metadata(name='会場図', path="アーカイブ/2025/11: '25NF")['event_year'], 2025)

    def test_weak_material_name_does_not_lock_to_dense_first_or_exclude_discord(self):
        public = Chunk('public','d','public evidence',0,{'source_type':'hatenablog','access_scope':{'visibility':'public'}})
        denied = Chunk('denied','secret','restricted',0,{'source_type':'docs','access_scope':{'visibility':'admin'}})
        service = RagService(config=replace(_rag_config(), material_name_candidates_enabled=True),
                             router=None, retrieval=SimpleNamespace(retrieve=lambda *a, **k:[public,denied]),
                             generation=None, reranker=None)
        with (patch.object(service, '_match_material_entries', return_value=[]),
              patch.object(service, '_material_name_dense_fallback_contexts', side_effect=AssertionError('weak lock'))):
            result = service._retrieve_material_route_chunks(query='未知の原稿',
                decision=RoutingDecision('material_search',material_names=('未知の原稿',)),recency_mode='off',
                force_fast_mode=False, access_context=AccessContext())
        self.assertEqual(result, [public])

    def test_cached_metadata_refresh_keeps_extraction_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'file.md'
            f=drive.DriveFile('id','empty','image/png','2025/25NF/empty','2026-01-01')
            drive._write_metadata_card(p,f,status='image_not_extracted')
            content=p.read_text()
            drive._refresh_cached_metadata(p,replace(f,web_view_link='https://drive.google.com/file/d/id/view'))
            self.assertEqual(p.read_text(), content)
            meta=json.loads(p.with_suffix('.md.meta.json').read_text())
            self.assertEqual(meta['extraction_status'],'image_not_extracted')
            self.assertTrue(meta['drive_web_view_link'])
