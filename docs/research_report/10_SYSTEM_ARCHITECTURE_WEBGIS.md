# System architecture and WebGIS

The implemented research architecture separates Earth Engine acquisition, immutable raw/normalized artifacts, local QC/reconciliation, analytical integration and presentation. Durable intent, remote-operation identity, checksum validation, resource accounting and atomic checkpoint writes make long executions resumable without duplicate exports.

The local database design separates observations, source scenes, model outputs and hotspot products. SQL/ERD files are proposals only; production PostgreSQL/PostGIS was not modified. API contracts and adapters were locally/synthetically tested, not deployed.

The offline Annual 2025 WebGIS uses twelve real monthly shards, displays missingness/QA/provenance and the observed annual hotspot layer, and exposes corrected Model A research metrics. `figures/webgis_offline_edge.png` is the captured interface. Vercel production was not changed.
