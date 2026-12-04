
-- LOCAL PROPOSAL ONLY. Do not apply to production without G8 authorization.
CREATE SCHEMA IF NOT EXISTS urbancool_research;
CREATE TABLE urbancool_research.dataset_version (
  dataset_version_id text PRIMARY KEY,
  master_sha256 char(64) NOT NULL,
  status text NOT NULL CHECK (status IN ('DEVELOPMENT','VALIDATED','RETIRED')),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE urbancool_research.grid_cell (
  cell_id text PRIMARY KEY,
  analysis_geometry geometry(Polygon,4326) NOT NULL,
  former_region text,
  spatial_block_id text,
  is_boundary_cell boolean NOT NULL
);
CREATE INDEX grid_cell_geometry_gix ON urbancool_research.grid_cell USING gist (analysis_geometry);
CREATE TABLE urbancool_research.monthly_observation (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  year smallint NOT NULL CHECK (year BETWEEN 2022 AND 2025),
  month smallint NOT NULL CHECK (month BETWEEN 1 AND 12),
  dataset_version_id text NOT NULL REFERENCES urbancool_research.dataset_version(dataset_version_id),
  observed_lst_c double precision,
  observation_status text NOT NULL,
  qa_profile text,
  valid_support_fraction double precision,
  source_scene_count integer,
  PRIMARY KEY (cell_id, year, month, dataset_version_id),
  CHECK (observed_lst_c IS NULL OR observation_status IN ('OBSERVED_VALID','OBSERVED_ANOMALY_FLAGGED'))
);
CREATE INDEX monthly_observation_period_idx ON urbancool_research.monthly_observation(year,month);
CREATE TABLE urbancool_research.source_scene (
  source_scene_id text PRIMARY KEY,
  source_dataset text NOT NULL,
  acquisition_time timestamptz,
  publication_time timestamptz,
  lineage_status text NOT NULL
);
CREATE TABLE urbancool_research.observation_source (
  cell_id text NOT NULL,
  year smallint NOT NULL,
  month smallint NOT NULL,
  dataset_version_id text NOT NULL,
  source_scene_id text NOT NULL REFERENCES urbancool_research.source_scene(source_scene_id),
  PRIMARY KEY (cell_id,year,month,dataset_version_id,source_scene_id),
  FOREIGN KEY (cell_id,year,month,dataset_version_id)
    REFERENCES urbancool_research.monthly_observation(cell_id,year,month,dataset_version_id)
);
CREATE TABLE urbancool_research.model_output (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  year smallint NOT NULL,
  month smallint NOT NULL,
  model_version text NOT NULL,
  output_role text NOT NULL CHECK (output_role IN ('ESTIMATED_RESEARCH_ONLY','FORECAST_RESEARCH_ONLY')),
  lst_c double precision,
  uncertainty_c double precision,
  support_status text NOT NULL,
  PRIMARY KEY (cell_id,year,month,model_version,output_role)
);
CREATE TABLE urbancool_research.hotspot_output (
  cell_id text NOT NULL REFERENCES urbancool_research.grid_cell(cell_id),
  period_id text NOT NULL,
  protocol_version text NOT NULL,
  product_role text NOT NULL CHECK (product_role IN ('ANNUAL_OBSERVED','MULTIYEAR_OBSERVED','MODEL_ASSISTED_RESEARCH')),
  hotspot_status text NOT NULL,
  eligible_periods integer,
  hotspot_frequency double precision,
  PRIMARY KEY (cell_id,period_id,protocol_version,product_role)
);
