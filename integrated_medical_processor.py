import torch
from typing import Dict, List
from PIL import Image
from torchvision import transforms
from advanced_medical_ocr import AdvancedMedicalOCR
from custom_handwriting_model import MedicalHandwritingRecognizer

class IntegratedMedicalProcessor:
    def __init__(self):
        self.advanced_ocr = AdvancedMedicalOCR()
        self.custom_model = self._load_custom_model()
        # self.medical_corrector = MedicalTextCorrector() # Clase no provista en el contexto
        
    def _load_custom_model(self):
        """Carga modelo personalizado entrenado"""
        model = MedicalHandwritingRecognizer()
        checkpoint = torch.load('./models/best_medical_ocr.pth')
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return model
    
    def process_medical_document(self, file_path: str) -> Dict:
        """
        Pipeline completo para documentos médicos manuscritos
        """
        results = {
            'raw_extractions': [],
            'final_text': '',
            'confidence': 0.0,
            'medical_data': {}
        }
        
        # 1. Detección de tipo de documento
        doc_type = self._detect_document_type(file_path)
        
        # 2. Si es PDF, extraer imágenes
        if file_path.endswith('.pdf'):
            images = self._extract_images_from_pdf(file_path)
        else:
            images = [file_path]
        
        # 3. Procesar cada imagen
        for img_path in images:
            # Usar múltiples modelos
            ocr_result = self.advanced_ocr.extract_medical_handwriting(img_path)
            
            # Usar modelo custom si confidence es baja
            if ocr_result['confidence_scores'].get('average', 0) < 0.7:
                custom_result = self._process_with_custom_model(img_path)
                ocr_result['individual_results'].append({
                    'model': 'Custom Medical Model',
                    'text': custom_result['text'],
                    'confidence': custom_result['confidence']
                })
            
            results['raw_extractions'].append(ocr_result)
        
        # 4. Consolidar resultados
        results['final_text'] = self._consolidate_results(results['raw_extractions'])
        
        # 5. Extraer información estructurada médica
        results['medical_data'] = self._extract_structured_medical_data(
            results['final_text']
        )
        
        # 6. Validación médica
        results['validation'] = self._validate_medical_content(results['medical_data'])
        
        return results
    
    def _process_with_custom_model(self, image_path: str) -> Dict:
        """Procesa con modelo personalizado"""
        image = Image.open(image_path)
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            output = self.custom_model(image_tensor)
            # Decodificar output a texto
            text = self._decode_output(output)
        
        return {
            'text': text,
            'confidence': self._calculate_model_confidence(output)
        }