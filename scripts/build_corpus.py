"""Fetch the public documents in :mod:`app.data.corpus` and stage them for ingestion.

Run before the first ``terraform apply`` that creates the search data store, and
again whenever a source changes::

    uv run --extra corpus python scripts/build_corpus.py
    uv run --extra corpus python scripts/build_corpus.py \
        --upload "$(terraform output -raw corpus_bucket_uri)" \
        --ingest "$(terraform output -raw corpus_data_store)"

What it does, and why each part is the way it is:

* **Everything or nothing.** A partial corpus is the dangerous outcome: the
  agent still answers, still cites, and simply never surfaces whatever failed
  to download. So a single failed source is a non-zero exit and no upload.
* **PDFs are never parsed.** Agent Platform Search extracts them itself, and a
  CMS fact sheet is a two-column layout with callout boxes that any text
  extractor turns into interleaved nonsense. The bytes go up untouched.
* **Extracted HTML carries a provenance header.** Citations come from
  ``app/data/corpus.py``, not from the file, but a stray object in a bucket
  should still say where it came from.
* **Output is deterministic given the sources.** No timestamps in the body, so
  re-running only produces a diff when a publisher actually changed something.

The corpus is not committed. It is several megabytes of other people's
copyright-free-but-not-ours text, it is reproducible from this script, and
checking it in would mean reviewing a 400 KB diff every time a footer changed.
``artifacts/`` is gitignored for the same reason.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

from app.data.corpus import CORPUS_DOCUMENT_PREFIX, CORPUS_DOCUMENTS, CorpusDocument

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "artifacts" / "corpus"

MINIMUM_USEFUL_CHARS = 1_500
"""Below this, a fetch "succeeded" but returned a cookie wall, a JavaScript
shell or an error page. Every real document in the corpus is far longer, so a
short result is a failure however healthy the status code looked."""

MINIMUM_PDF_BYTES = 20_000
"""Same guard for the PDFs. Every fact sheet in the corpus is over a megabyte;
anything this small is an error page that a CDN served with the wrong type."""

REQUEST_TIMEOUT_SECONDS = 60

_HEADERS = {
    # A plain urllib user agent is refused by several of these publishers.
    # Identifying the client honestly and accepting HTML is enough for the ones
    # that remain in the corpus; the ones that need more than that were dropped
    # rather than worked around (see app/data/corpus.py).
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_FEDERAL_REGISTER_DOC = re.compile(r"federalregister\.gov/d/(?P<doc>[\w-]+)")

_STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    # Page furniture. Stripped by landmark rather than by class name, which is
    # the one thing every one of these publishers marks up the same way.
    "nav",
    "header",
    "footer",
    "aside",
    # Form *controls* only. Stripping <form> itself was a bug worth recording:
    # California Legislative Information is a JSF application and wraps the
    # entire statute in one, so every leginfo page extracted to 42 characters
    # while returning a healthy 170 KB.
    "input",
    "select",
    "button",
    "textarea",
)

_MAIN_SELECTORS = (
    "main",
    "article",
    "#main-content",
    # Legislative Information again: the statute lives in one of these two and
    # its #content is always empty, so both have to be tried first.
    "#codeLawSectionNoHead",
    "#manylawsections",
    "#content",
    "[role=main]",
)

_MAIN_SELECTOR_MIN_SHARE = 0.5
"""How much of the page's remaining prose the chosen container has to hold
before it is believed. A ``<main>`` holding a small fraction of the page is a
theme that put the content somewhere else, not a short document, so the
extractor falls back to the whole body rather than index a fragment."""

_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


def _get_bytes(url: str) -> bytes:
    """Fetch a URL as raw bytes.

    Args:
        url: The absolute URL to fetch.

    Returns:
        The response body.

    Raises:
        urllib.error.URLError: If the request fails or is refused.
    """
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return response.read()


def _get(url: str) -> str:
    """Fetch a URL as text.

    Args:
        url: The absolute URL to fetch.

    Returns:
        The decoded response body.

    Raises:
        urllib.error.URLError: If the request fails or is refused.
    """
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def _html_to_text(html: str) -> str:
    """Reduce a page to the prose a reader would see.

    Navigation, cookie banners and script tags are the bulk of a modern
    government page and all of it is noise in an index: it dilutes the
    embedding, and it produces snippets like "Skip to main content".

    Args:
        html: The raw page source.

    Returns:
        Extracted plain text.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_STRIP_TAGS):
        tag.decompose()

    whole = _collapse(soup.get_text("\n"))
    for selector in _MAIN_SELECTORS:
        root = soup.select_one(selector)
        if root is None:
            continue
        text = _collapse(root.get_text("\n"))
        if len(text) >= _MAIN_SELECTOR_MIN_SHARE * len(whole):
            return text
        break
    return whole


def _collapse(text: str) -> str:
    """Strip per-line whitespace and squeeze runs of blank lines.

    Args:
        text: Text pulled out of a page.

    Returns:
        The same text with the layout artefacts removed.
    """
    lines = [line.strip() for line in text.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _BLANK_LINES.sub("\n\n", _TRAILING_SPACE.sub("\n", joined)).strip()


def _fetch_federal_register(document_number: str) -> str:
    """Fetch a Federal Register notice as the published plain text.

    The Federal Register serves the authoritative text of each notice through
    its API, so there is no HTML to strip and no risk of losing a table to an
    extractor.

    Args:
        document_number: The FR document number, e.g. ``2026-00755``.

    Returns:
        The notice's full published text.
    """
    import json

    metadata = json.loads(
        _get(
            f"https://www.federalregister.gov/api/v1/documents/"
            f"{document_number}.json?fields[]=raw_text_url"
        )
    )
    return _get(metadata["raw_text_url"]).strip()


def _header(document: CorpusDocument, retrieved_on: datetime.date) -> str:
    """Build the provenance block prepended to every extracted document."""
    return "\n".join(
        (
            f"Title: {document.title}",
            f"Publisher: {document.publisher}",
            f"Source: {document.source_url}",
            f"Retrieved: {retrieved_on.isoformat()}",
            f"Corpus document ID: {document.document_id}",
            "",
            "-" * 72,
            "",
        )
    )


def build(document: CorpusDocument, retrieved_on: datetime.date) -> bytes:
    """Fetch one corpus document and return the bytes to index.

    Args:
        document: The corpus entry to fetch.
        retrieved_on: The date recorded in the provenance header. Ignored for
            PDFs, which are stored exactly as published.

    Returns:
        The PDF as downloaded, or a provenance header followed by extracted
        text, UTF-8 encoded.

    Raises:
        ValueError: If the fetch returned too little to be the document.
    """
    if document.is_pdf:
        pdf = _get_bytes(document.source_url)
        if not pdf.startswith(b"%PDF") or len(pdf) < MINIMUM_PDF_BYTES:
            raise ValueError(
                f"{len(pdf)} bytes starting {pdf[:8]!r} is not the published "
                "PDF -- the publisher served an error page with a 200."
            )
        return pdf

    match = _FEDERAL_REGISTER_DOC.search(document.source_url)
    if match:
        body = _fetch_federal_register(match.group("doc"))
    else:
        body = _html_to_text(_get(document.source_url))

    if len(body) < MINIMUM_USEFUL_CHARS:
        raise ValueError(
            f"{len(body)} characters is too short to be this document -- the "
            "publisher most likely served a bot wall or an error page."
        )
    return (_header(document, retrieved_on) + body + "\n").encode()


def upload(destination: str, staged: Path) -> None:
    """Mirror the staged corpus into the GCS bucket the connector reads.

    Args:
        destination: ``gs://<bucket>`` or ``gs://<bucket>/<prefix>``.
        staged: The local directory holding ``documents/``.
    """
    from google.cloud import storage

    bucket_name, _, prefix = destination.removeprefix("gs://").partition("/")
    bucket = storage.Client().bucket(bucket_name)
    for path in sorted((staged / CORPUS_DOCUMENT_PREFIX).iterdir()):
        name = f"{prefix.rstrip('/')}/" if prefix else ""
        blob = bucket.blob(f"{name}{CORPUS_DOCUMENT_PREFIX}{path.name}")
        content_type = (
            "application/pdf" if path.suffix == ".pdf" else "text/plain; charset=utf-8"
        )
        blob.upload_from_filename(path, content_type=content_type)
        print(f"  uploaded gs://{bucket_name}/{blob.name}")


def ingest(data_store: str, source: str) -> None:
    """Import the uploaded corpus into the search index and wait for it.

    Reconciliation is ``FULL``, not ``INCREMENTAL``, and that is the whole
    point of doing this here rather than leaving a data connector to poll:
    ``FULL`` deletes indexed documents that are no longer in the bucket. When a
    source is dropped from :data:`app.data.corpus.CORPUS_DOCUMENTS`, the search
    tool stops citing it immediately -- but until the index forgets it too, it
    keeps coming back as a hit that the tool then has to discard, which costs a
    result slot on every query. One import, one consistent state.

    Args:
        data_store: Full data store resource name, from the
            ``corpus_data_store`` Terraform output.
        source: ``gs://<bucket>`` or ``gs://<bucket>/<prefix>`` holding the
            staged corpus.

    Raises:
        RuntimeError: If the import finishes with per-document errors.
    """
    from google.api_core.client_options import ClientOptions
    from google.cloud import discoveryengine_v1 as discoveryengine

    from app.config.search import api_endpoint

    endpoint = api_endpoint(data_store)
    client = discoveryengine.DocumentServiceClient(
        client_options=ClientOptions(api_endpoint=endpoint) if endpoint else None
    )
    request = discoveryengine.ImportDocumentsRequest(
        parent=f"{data_store}/branches/default_branch",
        gcs_source=discoveryengine.GcsSource(
            input_uris=[f"{source.rstrip('/')}/{CORPUS_DOCUMENT_PREFIX}*"],
            data_schema="content",
        ),
        reconciliation_mode=(
            discoveryengine.ImportDocumentsRequest.ReconciliationMode.FULL
        ),
    )
    print(f"\nImporting into {data_store} ...")
    response = client.import_documents(request=request).result(timeout=1800)
    if response.error_samples:
        raise RuntimeError(
            f"Import reported {len(response.error_samples)} document error(s); "
            f"first: {response.error_samples[0].message}"
        )
    print("Import complete. Indexing continues for a few minutes.")


def main() -> int:
    """Fetch every corpus document, stage it, and optionally upload.

    Returns:
        0 if every source was fetched, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload",
        metavar="GS_URI",
        help="Bucket to mirror the corpus into, e.g. gs://my-project-docs.",
    )
    parser.add_argument(
        "--ingest",
        metavar="DATA_STORE",
        help=(
            "Data store to import the uploaded corpus into, from the "
            "corpus_data_store Terraform output. Requires --upload."
        ),
    )
    parser.add_argument(
        "--retrieved-on",
        type=datetime.date.fromisoformat,
        default=datetime.date.today(),
        help="Date recorded in each provenance header (default: today).",
    )
    args = parser.parse_args()
    if args.ingest and not args.upload:
        parser.error("--ingest imports what --upload put in the bucket; pass both.")

    target = OUTPUT_DIR / CORPUS_DOCUMENT_PREFIX
    target.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, str]] = []
    for document in CORPUS_DOCUMENTS:
        try:
            payload = build(document, args.retrieved_on)
        except (urllib.error.URLError, ValueError, KeyError, OSError) as exc:
            failures.append((document.document_id, str(exc)))
            print(f"FAILED  {document.document_id}: {exc}")
            continue
        (target / document.object_name).write_bytes(payload)
        print(f"ok      {document.object_name:<45} {len(payload):>9,} bytes")

    if failures:
        print(
            f"\n{len(failures)} of {len(CORPUS_DOCUMENTS)} sources failed. Nothing "
            "was uploaded: a corpus missing a document answers questions about "
            "it with silence rather than with an error."
        )
        return 1

    print(f"\n{len(CORPUS_DOCUMENTS)} documents staged in {target}")
    if args.upload:
        upload(args.upload, OUTPUT_DIR)
    if args.ingest:
        ingest(args.ingest, args.upload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
