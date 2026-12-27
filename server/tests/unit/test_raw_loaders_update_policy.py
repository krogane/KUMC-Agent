from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.infra.loaders.crafters_colony import CraftersColonyLoader
from kumc_agent.infra.loaders.google_drive import GoogleDriveLoader
from kumc_agent.infra.loaders.hatenablog import HatenaBlogLoader
from kumc_agent.infra.loaders.x import XPostsLoader
import kumc_agent.infra.loaders.crafters_colony_impl as crafters_impl
import kumc_agent.infra.loaders.google_drive_impl as drive_impl
import kumc_agent.infra.loaders.hatenablog_impl as hatena_impl
import kumc_agent.infra.loaders.x_impl as x_impl
from kumc_agent.infra.loaders.common import DRIVE_DOC_MIME
from kumc_agent.infra.loaders.x_impl import XConvertStats


class RawLoaderUpdatePolicyTests(unittest.TestCase):
    def test_google_drive_loader_enables_up_to_date_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            loader = GoogleDriveLoader(
                folder_id="folder-id",
                credentials_path="/tmp/creds.json",
                raw_dir=Path(td),
                max_files=100,
                batch_size=20,
                download_max_retries=3,
                download_retry_initial_delay_seconds=0.5,
                download_retry_max_delay_seconds=8.0,
                download_retry_backoff_multiplier=2.0,
                pdf_ocr_model_path="/tmp/ocr-model",
            )

            with patch(
                "kumc_agent.infra.loaders.google_drive_impl.download_drive_markdown",
                return_value=(2, 3),
            ) as mocked:
                loaded = loader.load()

            self.assertEqual(5, loaded)
            mocked.assert_called_once()
            kwargs = mocked.call_args.kwargs
            self.assertTrue(kwargs["skip_existing"])
            self.assertTrue(kwargs["update_existing"])
            self.assertTrue(kwargs["sync_deleted"])

    def test_hatenablog_loader_enables_up_to_date_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            loader = HatenaBlogLoader(raw_dir=Path(td))
            with patch(
                "kumc_agent.infra.loaders.hatenablog_impl.download_hatenablog_articles",
                return_value=7,
            ) as mocked:
                loaded = loader.load()

            self.assertEqual(7, loaded)
            mocked.assert_called_once()
            kwargs = mocked.call_args.kwargs
            self.assertTrue(kwargs["skip_existing"])
            self.assertTrue(kwargs["update_existing"])
            self.assertTrue(kwargs["sync_deleted"])

    def test_crafters_colony_loader_enables_up_to_date_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            loader = CraftersColonyLoader(
                raw_dir=Path(td),
                author_url="https://example.com",
                max_pages=3,
                max_articles=20,
            )
            with patch(
                "kumc_agent.infra.loaders.crafters_colony_impl.download_crafters_colony_articles",
                return_value=4,
            ) as mocked:
                loaded = loader.load()

            self.assertEqual(4, loaded)
            mocked.assert_called_once()
            kwargs = mocked.call_args.kwargs
            self.assertTrue(kwargs["skip_existing"])
            self.assertTrue(kwargs["update_existing"])
            self.assertTrue(kwargs["sync_deleted"])

    def test_x_loader_enables_up_to_date_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            loader = XPostsLoader(raw_dir=Path(td))
            with patch(
                "kumc_agent.infra.loaders.x_impl.convert_x_tweets_js_to_jsonl",
                return_value=XConvertStats(files=1, posts=9, skipped_invalid=0),
            ) as mocked:
                loaded = loader.load()

            self.assertEqual(9, loaded)
            mocked.assert_called_once()
            kwargs = mocked.call_args.kwargs
            self.assertTrue(kwargs["skip_existing"])
            self.assertTrue(kwargs["update_existing"])
            self.assertTrue(kwargs["sync_deleted"])


class AuthoritativeInventorySafetyTests(unittest.TestCase):
    @staticmethod
    def _write_export(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stale", encoding="utf-8")
        path.with_suffix(path.suffix + ".meta.json").write_text(
            "{}",
            encoding="utf-8",
        )

    def test_drive_uses_full_inventory_for_cleanup_before_applying_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            docs_dir = root / "docs"
            sheets_dir = root / "sheets"
            process_file = drive_impl.DriveFile(
                file_id="process",
                name="process",
                mime_type=DRIVE_DOC_MIME,
                path="process",
                modified_time="2026-08-03T00:00:00Z",
            )
            retained_file = drive_impl.DriveFile(
                file_id="retained",
                name="retained",
                mime_type=DRIVE_DOC_MIME,
                path="retained",
                modified_time="2026-08-03T00:00:00Z",
            )
            retained_path = docs_dir / drive_impl._build_output_filename(  # noqa: SLF001
                retained_file,
                extension=".md",
            )
            deleted_path = docs_dir / "deleted__old.md"
            self._write_export(retained_path)
            self._write_export(deleted_path)
            drive_service = object()

            with (
                patch.object(
                    drive_impl,
                    "_build_google_credentials",
                    return_value=object(),
                ),
                patch.object(
                    drive_impl,
                    "_build_drive_service",
                    return_value=drive_service,
                ),
                patch.object(
                    drive_impl,
                    "_list_drive_files",
                    return_value=[process_file, retained_file],
                ) as list_files,
                patch.object(
                    drive_impl,
                    "_download_export_bytes",
                    return_value=b"current body",
                ),
            ):
                result = drive_impl.download_drive_markdown(
                    drive_folder_id="folder-id",
                    docs_dir=docs_dir,
                    sheets_dir=sheets_dir,
                    google_application_credentials="",
                    pdf_ocr_model_path="",
                    drive_max_files=1,
                    sync_deleted=True,
                )

            self.assertEqual(result, (1, 0))
            list_files.assert_called_once_with(drive_service, "folder-id", include_metadata_only=False)
            self.assertTrue(retained_path.exists())
            self.assertFalse(deleted_path.exists())
            self.assertFalse(
                deleted_path.with_suffix(deleted_path.suffix + ".meta.json").exists()
            )

    def test_drive_complete_empty_inventory_removes_all_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            docs_dir = root / "docs"
            sheets_dir = root / "sheets"
            doc_path = docs_dir / "doc-id__old.md"
            sheet_path = sheets_dir / "sheet-id__old.csv"
            self._write_export(doc_path)
            self._write_export(sheet_path)

            with (
                patch.object(
                    drive_impl,
                    "_build_google_credentials",
                    return_value=object(),
                ),
                patch.object(
                    drive_impl,
                    "_build_drive_service",
                    return_value=object(),
                ),
                patch.object(drive_impl, "_list_drive_files", return_value=[]),
            ):
                result = drive_impl.download_drive_markdown(
                    drive_folder_id="folder-id",
                    docs_dir=docs_dir,
                    sheets_dir=sheets_dir,
                    google_application_credentials="",
                    pdf_ocr_model_path="",
                    drive_max_files=1,
                    sync_deleted=True,
                )

            self.assertEqual(result, (0, 0))
            self.assertFalse(doc_path.exists())
            self.assertFalse(sheet_path.exists())
            self.assertFalse(
                doc_path.with_suffix(doc_path.suffix + ".meta.json").exists()
            )
            self.assertFalse(
                sheet_path.with_suffix(sheet_path.suffix + ".meta.json").exists()
            )

    def test_hatenablog_feed_page_limit_marks_inventory_incomplete(self) -> None:
        feed_xml = """
        <feed xmlns="http://www.w3.org/2005/Atom">
          <link rel="next" href="/feed?page=2" />
        </feed>
        """
        with (
            patch.object(hatena_impl, "_MAX_FEED_PAGES", 1),
            patch.object(hatena_impl, "_http_get_text", return_value=feed_xml),
        ):
            entries, inventory_complete = hatena_impl._collect_entries(  # noqa: SLF001
                "https://example.com/"
            )

        self.assertEqual(entries, [])
        self.assertFalse(inventory_complete)

    def test_hatenablog_feed_cycle_marks_inventory_incomplete(self) -> None:
        feed_xml = """
        <feed xmlns="http://www.w3.org/2005/Atom">
          <link rel="next" href="/feed" />
        </feed>
        """
        with patch.object(hatena_impl, "_http_get_text", return_value=feed_xml):
            entries, inventory_complete = hatena_impl._collect_entries(  # noqa: SLF001
                "https://example.com/"
            )

        self.assertEqual(entries, [])
        self.assertFalse(inventory_complete)

    def test_hatenablog_cleanup_requires_complete_inventory(self) -> None:
        for inventory_complete, should_exist in ((True, False), (False, True)):
            with self.subTest(inventory_complete=inventory_complete):
                with tempfile.TemporaryDirectory() as td:
                    output_dir = Path(td)
                    stale_path = output_dir / "entry-id__old.md"
                    self._write_export(stale_path)
                    with patch.object(
                        hatena_impl,
                        "_collect_entries",
                        return_value=([], inventory_complete),
                    ):
                        result = hatena_impl.download_hatenablog_articles(
                            blog_url="https://example.com/",
                            output_dir=output_dir,
                            sync_deleted=True,
                        )

                    self.assertEqual(result, 0)
                    self.assertEqual(stale_path.exists(), should_exist)
                    self.assertEqual(
                        stale_path.with_suffix(
                            stale_path.suffix + ".meta.json"
                        ).exists(),
                        should_exist,
                    )

    def test_hatenablog_valid_empty_atom_feed_removes_exports(self) -> None:
        feed_xml = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "entry-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                hatena_impl,
                "_http_get_text",
                return_value=feed_xml,
            ):
                result = hatena_impl.download_hatenablog_articles(
                    blog_url="https://example.com/",
                    output_dir=output_dir,
                    sync_deleted=True,
                )

            self.assertEqual(result, 0)
            self.assertFalse(stale_path.exists())
            self.assertFalse(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_hatenablog_non_atom_response_preserves_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "entry-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                hatena_impl,
                "_http_get_text",
                return_value="<html><body>maintenance</body></html>",
            ):
                with self.assertRaisesRegex(ValueError, "not an Atom feed"):
                    hatena_impl.download_hatenablog_articles(
                        blog_url="https://example.com/",
                        output_dir=output_dir,
                        sync_deleted=True,
                    )

            self.assertTrue(stale_path.exists())
            self.assertTrue(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_hatenablog_entry_without_link_preserves_exports(self) -> None:
        feed_xml = """
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>entry-id</id>
            <title>broken entry</title>
          </entry>
        </feed>
        """
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "entry-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                hatena_impl,
                "_http_get_text",
                return_value=feed_xml,
            ):
                with self.assertRaisesRegex(ValueError, "missing an article link"):
                    hatena_impl.download_hatenablog_articles(
                        blog_url="https://example.com/",
                        output_dir=output_dir,
                        sync_deleted=True,
                    )

            self.assertTrue(stale_path.exists())
            self.assertTrue(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_hatenablog_article_failure_fails_refresh(self) -> None:
        entry = hatena_impl.HatenablogEntry(
            entry_id="entry-id",
            title="title",
            url="https://example.com/entry",
            created_at="2026-08-03T00:00:00Z",
            updated_at="2026-08-03T00:00:00Z",
            content_html="",
        )
        with tempfile.TemporaryDirectory() as td:
            with (
                patch.object(
                    hatena_impl,
                    "_collect_entries",
                    return_value=([entry], True),
                ),
                patch.object(
                    hatena_impl,
                    "_http_get_text",
                    side_effect=RuntimeError("fetch failed"),
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Hatenablog refresh failed for 1 article",
                ):
                    hatena_impl.download_hatenablog_articles(
                        blog_url="https://example.com/",
                        output_dir=Path(td),
                    )

    def test_crafters_inventory_fetch_failure_fails_refresh(self) -> None:
        with patch.object(
            crafters_impl,
            "_http_get_text",
            side_effect=RuntimeError("fetch failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "fetch failed"):
                crafters_impl._collect_article_urls(  # noqa: SLF001
                    author_url="https://example.com/author/test/",
                    max_pages=10,
                    max_articles=0,
                )

    def test_crafters_page_and_article_limits_mark_inventory_incomplete(self) -> None:
        cases = (
            (
                '<article class="post-123 entry-card">'
                '<a href="/123/">article</a></article>'
                '<a href="/author/test/page/2/">next</a>',
                1,
                0,
                ["https://example.com/123/"],
            ),
            (
                '<a href="/123/">article</a>',
                10,
                1,
                ["https://example.com/123/"],
            ),
        )
        for html, max_pages, max_articles, expected_urls in cases:
            with self.subTest(max_pages=max_pages, max_articles=max_articles):
                author_page = (
                    '<html><body class="archive author author-test">'
                    f"{html}</body></html>"
                )
                with patch.object(
                    crafters_impl,
                    "_http_get_text",
                    return_value=author_page,
                ):
                    urls, inventory_complete = (  # noqa: SLF001
                        crafters_impl._collect_article_urls(
                            author_url="https://example.com/author/test/",
                            max_pages=max_pages,
                            max_articles=max_articles,
                        )
                    )

                self.assertEqual(urls, expected_urls)
                self.assertFalse(inventory_complete)

    def test_crafters_cleanup_requires_complete_inventory(self) -> None:
        for inventory_complete, should_exist in ((True, False), (False, True)):
            with self.subTest(inventory_complete=inventory_complete):
                with tempfile.TemporaryDirectory() as td:
                    output_dir = Path(td)
                    stale_path = output_dir / "article-id__old.md"
                    self._write_export(stale_path)
                    with patch.object(
                        crafters_impl,
                        "_collect_article_urls",
                        return_value=([], inventory_complete),
                    ):
                        result = crafters_impl.download_crafters_colony_articles(
                            author_url="https://example.com/author/test/",
                            output_dir=output_dir,
                            sync_deleted=True,
                        )

                    self.assertEqual(result, 0)
                    self.assertEqual(stale_path.exists(), should_exist)
                    self.assertEqual(
                        stale_path.with_suffix(
                            stale_path.suffix + ".meta.json"
                        ).exists(),
                        should_exist,
                    )

    def test_crafters_valid_empty_author_page_removes_exports(self) -> None:
        author_page = """
        <html>
          <body class="archive author author-test">
            <section class="posts-not-found">No posts yet</section>
          </body>
        </html>
        """
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "article-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                crafters_impl,
                "_http_get_text",
                return_value=author_page,
            ):
                result = crafters_impl.download_crafters_colony_articles(
                    author_url="https://example.com/author/test/",
                    output_dir=output_dir,
                    sync_deleted=True,
                )

            self.assertEqual(result, 0)
            self.assertFalse(stale_path.exists())
            self.assertFalse(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_crafters_maintenance_page_preserves_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "article-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                crafters_impl,
                "_http_get_text",
                return_value="<html><body>maintenance</body></html>",
            ):
                with self.assertRaisesRegex(ValueError, "requested author archive"):
                    crafters_impl.download_crafters_colony_articles(
                        author_url="https://example.com/author/test/",
                        output_dir=output_dir,
                        sync_deleted=True,
                    )

            self.assertTrue(stale_path.exists())
            self.assertTrue(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_crafters_zero_link_author_shaped_page_preserves_exports(self) -> None:
        author_page = """
        <html>
          <body class="archive author author-test">
            <section class="maintenance">Temporarily unavailable</section>
          </body>
        </html>
        """
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "article-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                crafters_impl,
                "_http_get_text",
                return_value=author_page,
            ):
                with self.assertRaisesRegex(ValueError, "empty-inventory marker"):
                    crafters_impl.download_crafters_colony_articles(
                        author_url="https://example.com/author/test/",
                        output_dir=output_dir,
                        sync_deleted=True,
                    )

            self.assertTrue(stale_path.exists())
            self.assertTrue(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_crafters_unrecognized_post_link_preserves_exports(self) -> None:
        author_page = """
        <html>
          <body class="archive author author-test">
            <article class="post-123 entry-card">
              <a href="/works/changed-route/">post</a>
            </article>
          </body>
        </html>
        """
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)
            stale_path = output_dir / "article-id__old.md"
            self._write_export(stale_path)

            with patch.object(
                crafters_impl,
                "_http_get_text",
                return_value=author_page,
            ):
                with self.assertRaisesRegex(ValueError, "supported article URLs"):
                    crafters_impl.download_crafters_colony_articles(
                        author_url="https://example.com/author/test/",
                        output_dir=output_dir,
                        sync_deleted=True,
                    )

            self.assertTrue(stale_path.exists())
            self.assertTrue(
                stale_path.with_suffix(stale_path.suffix + ".meta.json").exists()
            )

    def test_crafters_article_failure_fails_refresh(self) -> None:
        article_url = "https://example.com/123/"
        with tempfile.TemporaryDirectory() as td:
            with (
                patch.object(
                    crafters_impl,
                    "_collect_article_urls",
                    return_value=([article_url], True),
                ),
                patch.object(
                    crafters_impl,
                    "_http_get_text",
                    side_effect=RuntimeError("fetch failed"),
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Crafters Colony refresh failed for 1 article",
                ):
                    crafters_impl.download_crafters_colony_articles(
                        author_url="https://example.com/author/test/",
                        output_dir=Path(td),
                    )

    def test_x_parse_failure_preserves_last_complete_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td)
            output_path = raw_dir / "posts.jsonl"
            output_path.write_text("previous-complete-output\n", encoding="utf-8")
            (raw_dir / "tweets.js").write_text(
                "window.YTD.tweets.part0 = [not-json]",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "refresh is incomplete"):
                x_impl.convert_x_tweets_js_to_jsonl(
                    raw_x_dir=raw_dir,
                    output_path=output_path,
                    skip_existing=False,
                    update_existing=False,
                    sync_deleted=True,
                )

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "previous-complete-output\n",
            )

    @staticmethod
    def _write_x_archive(
        path: Path,
        *,
        part: int,
        tweet_id: str,
        text: str,
    ) -> None:
        tweet = {
            "tweet": {
                "id_str": tweet_id,
                "full_text": text,
                "created_at": "Mon Aug 03 00:00:00 +0000 2026",
            }
        }
        path.write_text(
            f"window.YTD.tweets.part{part} = "
            + json.dumps([tweet], ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _read_x_output(output_path: Path) -> list[dict[str, object]]:
        return [
            json.loads(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
        ]

    def test_x_inventory_add_update_and_delete_always_reconverts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td)
            output_path = raw_dir / "posts.jsonl"
            first_path = raw_dir / "tweets-part0.js"
            second_path = raw_dir / "tweets-part1.js"
            self._write_x_archive(
                first_path,
                part=0,
                tweet_id="1",
                text="alpha",
            )

            first_stats = x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            self.assertEqual(first_stats.posts, 1)
            state_path = x_impl._inventory_state_path(output_path)  # noqa: SLF001
            self.assertTrue(state_path.exists())
            initial_state = state_path.read_bytes()

            self._write_x_archive(
                second_path,
                part=1,
                tweet_id="2",
                text="second",
            )
            added_stats = x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            self.assertEqual(added_stats.posts, 2)
            self.assertNotEqual(initial_state, state_path.read_bytes())

            original_stat = first_path.stat()
            self._write_x_archive(
                first_path,
                part=0,
                tweet_id="1",
                text="omega",
            )
            os.utime(
                first_path,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )
            updated_stats = x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            self.assertEqual(updated_stats.posts, 2)
            records = self._read_x_output(output_path)
            self.assertEqual({record["text"] for record in records}, {"omega", "second"})

            second_path.unlink()
            deleted_stats = x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            self.assertEqual(deleted_stats.posts, 1)
            records = self._read_x_output(output_path)
            self.assertEqual([record["text"] for record in records], ["omega"])

            first_path.unlink()
            empty_stats = x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            self.assertEqual(empty_stats.posts, 0)
            self.assertFalse(output_path.exists())
            self.assertTrue(state_path.exists())

    def test_x_corrupt_refresh_preserves_output_and_inventory_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td)
            output_path = raw_dir / "posts.jsonl"
            input_path = raw_dir / "tweets.js"
            self._write_x_archive(
                input_path,
                part=0,
                tweet_id="1",
                text="complete",
            )
            x_impl.convert_x_tweets_js_to_jsonl(
                raw_x_dir=raw_dir,
                output_path=output_path,
                skip_existing=True,
                update_existing=True,
                sync_deleted=True,
            )
            state_path = x_impl._inventory_state_path(output_path)  # noqa: SLF001
            complete_output = output_path.read_bytes()
            complete_state = state_path.read_bytes()

            input_path.write_text(
                "window.YTD.tweets.part0 = [not-json]",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "refresh is incomplete"):
                x_impl.convert_x_tweets_js_to_jsonl(
                    raw_x_dir=raw_dir,
                    output_path=output_path,
                    skip_existing=True,
                    update_existing=True,
                    sync_deleted=True,
                )

            self.assertEqual(output_path.read_bytes(), complete_output)
            self.assertEqual(state_path.read_bytes(), complete_state)

if __name__ == "__main__":
    unittest.main()
