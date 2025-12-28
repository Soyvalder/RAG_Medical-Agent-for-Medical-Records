import numpy as np
from nltk.metrics import edit_distance
import pandas as pd

class OCRAccuracyEvaluator:
    def __init__(self):
        self.test_samples = self._load_test_samples()
        
    def evaluate_model(self, model_name: str, extraction_function):
        """Evalúa precisión del modelo OCR"""
        results = []
        
        for sample in self.test_samples:
            # Extraer texto
            extracted = extraction_function(sample['image_path'])
            ground_truth = sample['ground_truth']
            
            # Calcular métricas
            char_accuracy = self._character_accuracy(extracted, ground_truth)
            word_accuracy = self._word_accuracy(extracted, ground_truth)
            medical_term_accuracy = self._medical_term_accuracy(extracted, ground_truth)
            
            results.append({
                'model': model_name,
                'char_accuracy': char_accuracy,
                'word_accuracy': word_accuracy,
                'medical_accuracy': medical_term_accuracy,
                'sample_type': sample['type']
            })
        
        # Generar reporte
        df = pd.DataFrame(results)
        print(f"\n=== Resultados para {model_name} ===")
        print(f"Character Accuracy: {df['char_accuracy'].mean():.2%}")
        print(f"Word Accuracy: {df['word_accuracy'].mean():.2%}")
        print(f"Medical Term Accuracy: {df['medical_accuracy'].mean():.2%}")
        print(f"\nPor tipo de documento:")
        print(df.groupby('sample_type')[['char_accuracy', 'medical_accuracy']].mean())
        
        return df
    
    def _character_accuracy(self, predicted: str, truth: str) -> float:
        """Calcula precisión a nivel de caracteres"""
        if not truth:
            return 0.0
        
        distance = edit_distance(predicted, truth)
        accuracy = 1 - (distance / len(truth))
        return max(0, accuracy)
    
    def _medical_term_accuracy(self, predicted: str, truth: str) -> float:
        """Evalúa precisión en términos médicos específicos"""
        medical_terms = self._extract_medical_terms(truth)
        if not medical_terms:
            return 1.0
        
        found_terms = sum(1 for term in medical_terms if term.lower() in predicted.lower())
        return found_terms / len(medical_terms)