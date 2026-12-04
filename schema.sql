-- Esquema MySQL: Perfilamiento Metabólico Preventivo
CREATE DATABASE IF NOT EXISTS clinica_metabolica
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE clinica_metabolica;

-- Dataset histórico limpio (sin columna de diagnóstico / outcome)
CREATE TABLE IF NOT EXISTS dataset_historico (
  id INT AUTO_INCREMENT PRIMARY KEY,
  edad INT NOT NULL,
  bmi DECIMAL(5,2) NOT NULL,
  glucosa DECIMAL(6,2) NOT NULL,
  presion_arterial DECIMAL(6,2) NOT NULL
) ENGINE=InnoDB;

-- Cada consulta hecha desde la web
CREATE TABLE IF NOT EXISTS historial_segmentacion (
  id INT AUTO_INCREMENT PRIMARY KEY,
  folio VARCHAR(40) NULL DEFAULT NULL,
  edad INT NOT NULL,
  peso_kg DECIMAL(5,1) NULL DEFAULT NULL,
  estatura_cm DECIMAL(4,1) NULL DEFAULT NULL,
  bmi DECIMAL(5,2) NOT NULL,
  glucosa DECIMAL(6,2) NOT NULL,
  presion_arterial DECIMAL(6,2) NOT NULL,
  cluster TINYINT NOT NULL,
  perfil VARCHAR(80) NOT NULL,
  distancia_centroide DECIMAL(8,4) NOT NULL,
  fecha TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_historial_perfil (perfil),
  INDEX idx_historial_folio (folio),
  INDEX idx_historial_fecha (fecha)
) ENGINE=InnoDB;