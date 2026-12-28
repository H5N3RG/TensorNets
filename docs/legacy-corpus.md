# Legacy corpus compatibility

New acquisitions default to the fixed, verified German Commons inventory.
The old catalogue search, unpinned Hub presets, speculative manifest preview,
manual descriptor editor and source-mix editing controls are not exposed in
the data panel. Existing run manifests, imported uploads, prepared tiles and
raw caches are not deleted or rewritten.

## Explicit recovery paths

- Resume a stopped build from its saved plan:
  `tns corpus resume <build_id>`. A deferred origin's cooldown remains in
  force across cancel/resume; completed tasks are retained.
- Re-prepare a previously activated dataset:
  `tns corpus prepare --target-gb <GB> --download-gb <GB>`.
  A missing or changed old source requires an explicit new selection.
- Explicit Wikimedia acquisition:
  `tns corpus build --wiki dewiki --date latest --language de`.
  This uses the v2 monthly export and publisher SHA-256 files; Wikimedia
  content is not public domain.
- Explicit legacy Croissant/CKAN inspection:
  `tns corpus inspect 'https://example.org/croissant.json' --text-field text`.
  Catalogue metadata alone is not a document licence. Use eligible returned
  resource IDs and pins, explicit approved hosts and the selected text field.
- Explicit arbitrary catalogue or direct-file descriptors can still be passed
  via `tns corpus build --sources-json '<array>'` for recovering a known
  workflow. Example checksum-pinned direct source (replace placeholders):

```json
[{"kind":"direct","url":"https://mirror.example.org/text.jsonl.gz",
  "sha256":"<64 lowercase hex characters>","size_bytes":12345,
  "defaults":{"format":"jsonl.gz","language":"de","license":"cc0-1.0","text_field":"text"},
  "weight":1}]
```

The legacy JSON/CSV mapper supports JSON pointers and pagination. All data and
catalogue downloads are HTTPS with explicit origin/redirect host validation.
If a legacy source needs authentication, only an environment-variable name is
stored; worker credentials must be locally configured as `TNS_CORPUS_*`.
Do not encode tokens in URLs or manifests. Unknown licences, HTML landing
pages, size/checksum mismatches and invalid metadata are rejected.

The old prepared Hub range importer can read only the bytes needed for selected
Parquet row groups. Those reads are revision-pinned, **not** publisher-verified
whole files. Use the fixed German Commons importer for new runs. Native
distributed/stream/local Hub modes remain executable only for old saved
configurations; they are not recommended for new training.

In the agent, legacy Hub commands remain explicitly discoverable by
`tns help hf`; default capability discovery and the system workflow prefer the
offline German Commons inventory. Existing uploader/CAS and evaluation
behavior are retained. The tiny bundled literary sample is a pipeline test,
not a representative language-model corpus.
