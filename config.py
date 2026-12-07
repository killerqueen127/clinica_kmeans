import os

DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DB", "clinica_metabolica"),
    "charset": "utf8mb4",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMG_DIR = os.path.join(BASE_DIR, "static", "img")
CSV_PIMA = os.path.join(BASE_DIR, "data", "pima.csv")
SCHEMA_SQL = os.path.join(BASE_DIR, "schema.sql")

FEATURES = ["edad", "bmi", "glucosa", "presion_arterial"]

# Rangos usados SOLO para limpiar el dataset de entrenamiento (train_model.py).
# No se modifican para que el modelo entrenado siga siendo el mismo.
RANGOS_ENTRENAMIENTO = {
    "edad": (18, 90),
    "bmi": (12.0, 60.0),
    "glucosa": (50.0, 300.0),
    "presion_arterial": (40.0, 140.0),
}

# Campos que el usuario captura en el formulario. El BMI ya no se captura:
# se calcula con peso y estatura y se envía al modelo como antes.
CAMPOS_ENTRADA = ["edad", "peso_kg", "estatura_cm", "glucosa", "presion_arterial"]

# Rangos aceptados por el formulario (min, max) — ampliados respecto al entrenamiento
RANGOS = {
    "edad": (18, 110),
    "peso_kg": (20.0, 350.0),
    "estatura_cm": (100.0, 230.0),
    "glucosa": (50.0, 600.0),
    "presion_arterial": (40.0, 200.0),
}

# Límites de sanidad para el IMC calculado (evita combinaciones peso/estatura absurdas)
RANGO_IMC_CALCULADO = (10.0, 100.0)

# El folio se genera automáticamente al guardar: PREFIJO-000123 (según el id)
FOLIO_PREFIJO = "PAC"
FOLIO_DIGITOS = 6

ETIQUETAS = {
    "edad": "Edad",
    "peso_kg": "Peso",
    "estatura_cm": "Estatura",
    "bmi": "Índice de masa corporal (BMI)",
    "glucosa": "Glucosa en sangre",
    "presion_arterial": "Presión arterial diastólica",
}

UNIDADES = {
    "edad": "años",
    "peso_kg": "kg",
    "estatura_cm": "cm",
    "bmi": "kg/m²",
    "glucosa": "mg/dL",
    "presion_arterial": "mm Hg",
}

# Orden creciente de riesgo metabólico (validado por centroides y prevalencia post-hoc)
PERFILES_ORDEN = [
    "Metabolismo Óptimo",
    "Riesgo Hipertensivo y Sobrepeso",
    "Resistencia Glucémica Temprana",
    "Seguimiento Prioritario",
]

COLORES_PERFIL = {
    "Metabolismo Óptimo": "#2E9C7A",
    "Riesgo Hipertensivo y Sobrepeso": "#E0A526",
    "Resistencia Glucémica Temprana": "#D9622B",
    "Seguimiento Prioritario": "#B3261E",
}

# Definición única de perfiles, niveles y recomendaciones alineada con los centroides reales
PERFILES_META = {
    "Metabolismo Óptimo": {
        "descripcion": (
            "Población más joven con los valores más bajos de glucosa, presión arterial y BMI "
            "dentro de la cohorte; menor carga metabólica relativa."
        ),
        "nivel": "Seguimiento rutinario",
        "recomendaciones": [
            "Mantener al menos 150 minutos semanales de actividad física aeróbica moderada.",
            "Conservar una alimentación variada, rica en fibra y baja en azúcares añadidos para evitar ganancia de peso.",
            "Repetir tamizaje preventivo de glucosa, peso y presión arterial una vez al año.",
        ],
    },
    "Riesgo Hipertensivo y Sobrepeso": {
        "descripcion": (
            "Adultos jóvenes con sobrepeso u obesidad y presión diastólica elevada, "
            "manteniendo aún niveles moderados de glucosa."
        ),
        "nivel": "Seguimiento preventivo",
        "recomendaciones": [
            "Reducir el consumo de sodio (menos de 5 g de sal al día) y alimentos ultraprocesados.",
            "Iniciar plan gradual de reducción de peso (5–10 % en 6 meses) con acompañamiento nutricional.",
            "Monitorear la presión arterial en casa semanalmente y llevar bitácora a consulta.",
        ],
    },
    "Resistencia Glucémica Temprana": {
        "descripcion": (
            "Adultos de mayor edad con elevación glucémica sostenida, presión en límite superior "
            "y sobrepeso u obesidad moderada: riesgo cardiometabólico intermedio-alto."
        ),
        "nivel": "Seguimiento reforzado",
        "recomendaciones": [
            "Reducir bebidas azucaradas y harinas refinadas; priorizar carbohidratos de bajo índice glucémico.",
            "Realizar caminatas de 30 minutos después de las comidas principales y ejercicios de fuerza 2 veces por semana.",
            "Solicitar glucosa en ayunas, hemoglobina glucosilada (HbA1c) y perfil lipídico cada 6 meses.",
        ],
    },
    "Seguimiento Prioritario": {
        "descripcion": (
            "Combinación de hiperglucemia marcada con obesidad severa y presión arterial elevada: "
            "mayor riesgo metabólico global del conjunto."
        ),
        "nivel": "Seguimiento prioritario",
        "recomendaciones": [
            "Agendar valoración médica integral prioritaria en las próximas semanas.",
            "Solicitar estudios complementarios: HbA1c, perfil lipídico, función renal y valoración cardiovascular.",
            "Implementar plan intensivo supervisado de nutrición, actividad física adaptada y control mensual.",
        ],
    },
}

# Casos clínicos de prueba rápida (verificados contra el modelo K-Means)
# (peso y estatura elegidos para que el IMC resultante coincida con el caso original)
PRESETS = [
    {"etiqueta": "Óptimo", "edad": 24, "peso_kg": 64.7, "estatura_cm": 170, "glucosa": 88, "presion_arterial": 64},
    {"etiqueta": "Hipertensivo", "edad": 31, "peso_kg": 108.7, "estatura_cm": 175, "glucosa": 102, "presion_arterial": 82},
    {"etiqueta": "Glucémico", "edad": 54, "peso_kg": 76.3, "estatura_cm": 160, "glucosa": 138, "presion_arterial": 80},
    {"etiqueta": "Prioritario", "edad": 35, "peso_kg": 107.5, "estatura_cm": 165, "glucosa": 172, "presion_arterial": 82},
]