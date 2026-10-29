CREATE DATABASE IF NOT EXISTS `sensor_week1_clarity` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;

USE `sensor_week1_clarity`;

CREATE TABLE IF NOT EXISTS `gateway` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  `c05_numeric` DOUBLE NULL,
  `c06_numeric` DOUBLE NULL,
  `c08_numeric` DOUBLE NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `motion` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  `motion_index` DOUBLE NULL,
  `immobility_duration` DOUBLE NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `equipment_events` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `patients` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `devices` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `nursing_events` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `risk_assessments` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  `risk_score` DOUBLE NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `judgment_history` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS `integrated_assessments` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
  `integrated_score` DOUBLE NULL,
  `priority` DOUBLE NULL,
  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;