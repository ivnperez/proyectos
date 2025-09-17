# config.py
"""
Archivo de configuración central para el proyecto de clasificación de tickets.
"""
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Rutas de Archivos ---
DATA_PATH = "tickets_soporte.csv"
MODEL_PATH = "ticket_classifier_model.joblib"

# --- Configuración de Datos ---
NUM_TICKETS_TO_GENERATE = 500
TICKET_CATEGORIES = {
    "Facturación": [
        "He recibido un cobro incorrecto en mi factura de este mes.",
        "Mi pago no se ha procesado correctamente, ¿pueden verificarlo?",
        "Tengo una pregunta sobre el monto total de mi última factura.",
        "Necesito cambiar el método de pago asociado a mi cuenta.",
        "¿Cuándo se realizará el próximo cobro en mi tarjeta de crédito?",
        "No entiendo un cargo específico en mi estado de cuenta."
    ],
    "Soporte Técnico": [
        "Mi conexión a internet está muy lenta desde ayer.",
        "No puedo acceder a mi cuenta, la contraseña no funciona.",
        "El servicio de televisión no tiene señal en algunos canales.",
        "¿Cómo puedo configurar el nuevo router que me enviaron?",
        "Se corta la conexión a internet de forma intermitente.",
        "El decodificador muestra un error y no enciende."
    ],
    "Ventas": [
        "Me gustaría saber sobre las ofertas para mejorar mi plan actual.",
        "Estoy interesado en contratar un paquete de canales premium.",
        "¿Qué promociones tienen para clientes nuevos?",
        "Quisiera añadir una línea de teléfono móvil a mi contrato.",
        "Un amigo me recomendó su servicio, ¿cómo puedo contratarlo?",
        "Necesito más velocidad de internet, ¿qué opciones hay disponibles?"
    ]
}

# --- Configuración del Modelo ---
# Aquí inyectamos las dependencias del modelo y el vectorizador
# Esto cumple con los principios de Inversión de Dependencias y Abierto/Cerrado.
# Si quieres probar un nuevo modelo, ¡solo cambias esta línea!
MODEL_INSTANCE = MultinomialNB()
VECTORIZER_INSTANCE = TfidfVectorizer()

# --- Parámetros de Entrenamiento ---
TEST_SIZE = 0.2
RANDOM_STATE = 42