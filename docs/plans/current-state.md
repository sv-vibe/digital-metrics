# Maintenance and verification plan

Baseline `59c2c3c2af466b8d3a43a1cc96180c6fdb2831c3`. [Current architecture decisions](../adr/README.md)

1. Identify the caller and requested metric in the [public API contract](../../DOCS.md). Record the input split, class scope, matching strategy, AP integration, backend and threshold source before comparing values.
2. For preprocessing or scoring changes, run the matching, NMS, preprocessing, transliteration, confidence calibration, AP and interval tests. Replay the [fixed-scoring and paired comparison cases](../../tests/test_shared_extraction.py) for ties, absent classes, empty images, original row IDs and correction-family membership. Compare the synthetic fixture with its stored expectation.
3. For an interface or output change, check the [legacy characterizations](../../tests/test_shared_legacy_characterization.py), dashboard rendering, inference and the library import boundary. Exercise each affected optional extra in its own supported environment. Review the [backend operating-point oracles](../../tests/test_backend_operating_oracles.py) for backend-specific counts and intervals. Tracker unit tests use a fake task.
4. Use the existing [repository checks](../../AGENTS.md) for the full suite, type check, lint, formatting and wheel. The [release procedure](../local-release.md) covers the tagged artifact. Keep measurements on historical production datasets and live integrations distinct from fixture results.

This plan supersedes the [shared computation extraction checklist](shared-extraction/plan.md) and its [architecture snapshot](shared-extraction/architecture.json). The [extraction evidence](shared-extraction/evidence-2026-10-12.md) and [remediation ledger](../review-remediation-2026-10-04.md) retain their dated results.

At this baseline, CSV input can coerce literal class names that survive in a DataFrame. Paired recall can also include out-of-split ground truth when callers pass broader status frames. Recheck both boundaries explicitly when changing them. [CSV identifier issue #57](https://github.com/sv-vibe/digital-metrics/issues/57) · [Paired split issue #56](https://github.com/sv-vibe/digital-metrics/issues/56)
