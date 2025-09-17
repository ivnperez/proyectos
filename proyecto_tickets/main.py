# main.py

# --- CÓDIGO DE DEPURACIÓN ---
try:
    import data_handler
    print("--- INFORMACIÓN DE DEPURACIÓN ---")
    print(f"Éxito al importar 'data_handler'.")
    print(f"Ruta del archivo que Python está usando: {data_handler.__file__}")
    print(f"Nombres definidos dentro del módulo: {dir(data_handler)}")
    print("--- FIN DE LA DEPURACIÓN ---\n")
except Exception as e:
    print(f"--- ERROR DE DEPURACIÓN: No se pudo importar 'data_handler'. Razón: {e} ---")
# --- FIN CÓDIGO DE DEPURACIÓN ---


"""
Punto de entrada principal para ejecutar el flujo de clasificación de tickets.
"""
import config
from data_handler import TicketDataHandler
from classifier import TicketClassifier

def run_training_pipeline():
    """Ejecuta el flujo completo de entrenamiento y evaluación."""
    
    # 1. Manejo de Datos
    data_handler = TicketDataHandler(config.__dict__)
    data_handler.generate_data_if_not_exists()
    X, y = data_handler.load_data()
    
    # 2. Inicialización del Clasificador
    # Se inyectan las dependencias definidas en el archivo de configuración
    classifier = TicketClassifier(
        model=config.MODEL_INSTANCE,
        vectorizer=config.VECTORIZER_INSTANCE,
        config=config.__dict__
    )

    # 3. Entrenamiento y Evaluación
    classifier.train(X, y)
    classifier.evaluate(X, y)
    
    # 4. Guardar el modelo
    classifier.save_model()


def run_prediction_example():
    """Carga un modelo entrenado y lo usa para una predicción."""
    print("\n--- EJEMPLO DE PREDICCIÓN CON MODELO CARGADO ---")
    
    # Carga el clasificador (modelo + vectorizador) desde el archivo
    loaded_classifier = TicketClassifier.load_from_file(config.__dict__)
    
    # Prueba con nuevos tickets
    tickets_de_prueba = [
        "Se me cobró dos veces la factura de este mes, necesito un reembolso.",
        "La luz roja del router está parpadeando y no tengo internet.",
        "Quiero saber si tienen alguna promoción para cambiar mi plan actual."
    ]

    for ticket in tickets_de_prueba:
        prediccion = loaded_classifier.predict(ticket)
        print(f"\nTicket: '{ticket}'")
        print(f"  -> Departamento Predicho: **{prediccion}**")


if __name__ == "__main__":
    # Ejecuta el flujo de entrenamiento
    run_training_pipeline()
    
    # Ejecuta un ejemplo de predicción
    run_prediction_example()