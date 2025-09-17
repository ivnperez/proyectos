# classifier.py
"""
Clase principal para el clasificador de tickets. Orquesta el flujo de ML.
Cumple con OCP y DIP al recibir el modelo/vectorizador como dependencias.
"""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from typing import Any, Tuple
import pandas as pd

class TicketClassifier:
    def __init__(self, model: Any, vectorizer: Any, config: dict):
        self.model = model
        self.vectorizer = vectorizer
        self.config = config

    def train(self, X: pd.Series, y: pd.Series) -> None:
        """Entrena el modelo y el vectorizador."""
        print("Iniciando el entrenamiento del modelo...")
        X_train, _, y_train, _ = train_test_split(
            X, y,
            test_size=self.config["TEST_SIZE"],
            random_state=self.config["RANDOM_STATE"],
            stratify=y
        )
        
        # Entrenar el vectorizador SOLO con los datos de entrenamiento
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        
        # Entrenar el modelo
        self.model.fit(X_train_tfidf, y_train)
        print("Modelo entrenado exitosamente.")

    def evaluate(self, X: pd.Series, y: pd.Series) -> None:
        """Evalúa el rendimiento del modelo en datos de prueba."""
        print("\nEvaluando el modelo...")
        _, X_test, _, y_test = train_test_split(
            X, y,
            test_size=self.config["TEST_SIZE"],
            random_state=self.config["RANDOM_STATE"],
            stratify=y
        )

        # Usar el vectorizador YA ENTRENADO para transformar los datos de prueba
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        predicciones = self.model.predict(X_test_tfidf)
        
        precision = accuracy_score(y_test, predicciones)
        print(f"Precisión (Accuracy) del modelo: {precision:.2%}")
        print("\nReporte de Clasificación Detallado:")
        print(classification_report(y_test, predicciones))

    def predict(self, ticket_text: str) -> str:
        """Realiza una predicción para un nuevo texto de ticket."""
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise RuntimeError("El vectorizador no ha sido entrenado. Llama a .train() primero.")
        
        texto_tfidf = self.vectorizer.transform([ticket_text])
        prediccion = self.model.predict(texto_tfidf)
        return prediccion[0]

    def save_model(self) -> None:
        """Guarda el modelo y el vectorizador entrenados en un archivo."""
        print(f"\nGuardando modelo en '{self.config['MODEL_PATH']}'...")
        # Guardamos un diccionario que contiene ambos objetos
        joblib.dump({'model': self.model, 'vectorizer': self.vectorizer}, self.config['MODEL_PATH'])
        print("Modelo guardado.")

    @classmethod
    def load_from_file(cls, config: dict) -> 'TicketClassifier':
        """Carga un clasificador entrenado desde un archivo."""
        print(f"Cargando modelo desde '{config['MODEL_PATH']}'...")
        try:
            data = joblib.load(config['MODEL_PATH'])
            # Retornamos una nueva instancia de la clase con el modelo y vectorizador cargados
            return cls(model=data['model'], vectorizer=data['vectorizer'], config=config)
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: El archivo de modelo {config['MODEL_PAtH']} no se encontró.")