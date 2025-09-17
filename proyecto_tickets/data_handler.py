# data_handler.py
"""
Responsable de la generación y carga de datos de tickets.
Cumple con el Principio de Responsabilidad Única (SRP).
"""
import pandas as pd
import random
import os
from typing import Dict, List, Tuple

class TicketDataHandler:
    def __init__(self, config: Dict):
        self.config = config

    def generate_data_if_not_exists(self) -> None:
        """Genera el archivo CSV con datos simulados si no existe."""
        if not os.path.exists(self.config["DATA_PATH"]):
            print(f"Archivo de datos no encontrado. Generando '{self.config['DATA_PATH']}'...")
            
            lista_tickets = []
            for _ in range(self.config["NUM_TICKETS_TO_GENERATE"]):
                categoria_elegida = random.choice(list(self.config["TICKET_CATEGORIES"].keys()))
                texto_elegido = random.choice(self.config["TICKET_CATEGORIES"][categoria_elegida])
                lista_tickets.append([texto_elegido, categoria_elegida])

            df_tickets = pd.DataFrame(lista_tickets, columns=['descripcion', 'departamento'])
            df_tickets.to_csv(self.config["DATA_PATH"], index=False)
            print("Archivo de datos generado exitosamente.")
        else:
            print("Archivo de datos ya existe.")

    def load_data(self) -> Tuple[pd.Series, pd.Series]:
        """Carga los datos desde el archivo CSV."""
        try:
            df = pd.read_csv(self.config["DATA_PATH"])
            X = df['descripcion']
            y = df['departamento']
            return X, y
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: El archivo {self.config['DATA_PATH']} no se encontró.")

# Esta línea confirmará que el archivo se ha leído completamente y sin errores de sintaxis.
print("Módulo 'data_handler' cargado y clase 'TicketDataHandler' definida.")