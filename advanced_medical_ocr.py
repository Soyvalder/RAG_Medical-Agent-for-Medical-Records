import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
import easyocr
import cv2
import numpy as np
from PIL import Image
import requests
from typing import List, Dict, Tuple
import paddle
from paddleocr import PaddleOCR
import os

class AdvancedMedicalOCR:
    def __init__(self):
        # 1. TrOCR de Microsoft - Excelente para handwriting
        self.trocr_processor = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-large-handwritten"
        )
        self.trocr_model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-large-handwritten"
        )
        
        # 2. PaddleOCR - Muy robusto para texto difícil
        self.paddle_ocr = PaddleOCR(
            use_angle_cls=True,
            lang='es',
            use_gpu=torch.cuda.is_available(),
            det_model_dir='./models/det/',
            rec_model_dir='./models/rec/',
            cls_model_dir='./models/cls/'
        )
        
        # 3. EasyOCR - Buen balance para múltiples idiomas
        self.easy_ocr = easyocr.Reader(
            ['es', 'en'], 
            gpu=torch.cuda.is_available()
        )
        
        # 4. Google Cloud Vision API (opcional pero MUY efectivo)
        self.use_cloud_vision = True
        self.vision_api_key = os.getenv('GOOGLE_VISION_API_KEY')
        
        # 5. AWS Textract para documentos médicos
        self.use_textract = True
        if self.use_textract:
            import boto3
            self.textract_client = boto3.client('textract')
    
    def preprocess_medical_handwriting(self, image: np.ndarray) -> List[np.ndarray]:
        """Preprocesamiento especializado para letra de médico"""
        results = []
        
        # 1. Imagen original mejorada
        enhanced = self._enhance_contrast(image)
        results.append(enhanced)
        
        # 2. Binarización adaptativa múltiple
        for block_size in [11, 15, 21]:
            binary = cv2.adaptiveThreshold(
                cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY),
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                2
            )
            results.append(binary)
        
        # 3. Morfología para conectar trazos rotos
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2,2))
        morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        results.append(morph)
        
        # 4. Deskewing (corrección de inclinación)
        deskewed = self._deskew(enhanced)
        results.append(deskewed)
        
        # 5. Super-resolución con ESRGAN para mejorar calidad
        super_res = self._apply_super_resolution(enhanced)
        results.append(super_res)
        
        return results
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Mejora contraste específicamente para tinta de lapicero"""
        # Convertir a LAB para mejor manipulación de contraste
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge y convertir back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Sharpening para hacer trazos más definidos
        kernel = np.array([[-1,-1,-1],
                           [-1, 9,-1],
                           [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        return sharpened
    
    def _apply_super_resolution(self, image: np.ndarray) -> np.ndarray:
        """Aplica super-resolución para mejorar calidad de imagen"""
        try:
            # Usar Real-ESRGAN para super-resolución
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            
            model = RRDBNet(num_in_ch=3, num_out_ch=3)
            upsampler = RealESRGANer(
                scale=4,
                model_path='./models/RealESRGAN_x4plus.pth',
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=False
            )
            
            output, _ = upsampler.enhance(image, outscale=2)
            return output
        except:
            # Fallback a interpolación bicúbica
            height, width = image.shape[:2]
            return cv2.resize(image, (width*2, height*2), interpolation=cv2.INTER_CUBIC)
    
    def extract_medical_handwriting(self, image_path: str) -> Dict:
        """
        Extracción multi-modelo para máxima precisión en letra médica
        """
        image = cv2.imread(image_path)
        preprocessed_images = self.preprocess_medical_handwriting(image)
        
        all_results = {
            'consensus_text': '',
            'individual_results': [],
            'confidence_scores': {},
            'medical_entities': [],
            'structured_data': {}
        }
        
        # 1. TrOCR (Mejor para handwriting)
        trocr_results = self._extract_with_trocr(preprocessed_images[0])
        all_results['individual_results'].append({
            'model': 'TrOCR',
            'text': trocr_results['text'],
            'confidence': trocr_results['confidence']
        })
        
        # 2. PaddleOCR (Muy robusto)
        paddle_results = self._extract_with_paddle(preprocessed_images[1])
        all_results['individual_results'].append({
            'model': 'PaddleOCR',
            'text': paddle_results['text'],
            'confidence': paddle_results['confidence']
        })
        
        # 3. EasyOCR
        easy_results = self._extract_with_easyocr(preprocessed_images[2])
        all_results['individual_results'].append({
            'model': 'EasyOCR',
            'text': easy_results['text'],
            'confidence': easy_results['confidence']
        })
        
        # 4. Google Cloud Vision (si está disponible)
        if self.use_cloud_vision and self.vision_api_key:
            cloud_results = self._extract_with_cloud_vision(image_path)
            all_results['individual_results'].append({
                'model': 'Google Vision',
                'text': cloud_results['text'],
                'confidence': cloud_results['confidence']
            })
        
        # 5. AWS Textract (especializado en documentos médicos)
        if self.use_textract:
            textract_results = self._extract_with_textract(image_path)
            all_results['individual_results'].append({
                'model': 'AWS Textract',
                'text': textract_results['text'],
                'confidence': textract_results['confidence'],
                'forms': textract_results.get('forms', []),
                'tables': textract_results.get('tables', [])
            })
        
        # 6. Consenso inteligente entre modelos
        all_results['consensus_text'] = self._build_consensus(
            all_results['individual_results']
        )
        
        # 7. Extracción de entidades médicas específicas
        all_results['medical_entities'] = self._extract_medical_entities(
            all_results['consensus_text']
        )
        
        # 8. Post-procesamiento con diccionario médico
        all_results['corrected_text'] = self._medical_spell_correction(
            all_results['consensus_text']
        )
        
        return all_results
    
    def _extract_with_trocr(self, image: np.ndarray) -> Dict:
        """Extracción con TrOCR de Microsoft"""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Dividir imagen en patches para mejor procesamiento
        patches = self._create_patches(pil_image)
        texts = []
        confidences = []
        
        for patch in patches:
            pixel_values = self.trocr_processor(
                images=patch, 
                return_tensors="pt"
            ).pixel_values
            
            generated_ids = self.trocr_model.generate(pixel_values)
            generated_text = self.trocr_processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0]
            
            texts.append(generated_text)
            
            # Calcular confidence con beam search
            with torch.no_grad():
                outputs = self.trocr_model.generate(
                    pixel_values,
                    return_dict_in_generate=True,
                    output_scores=True,
                    num_beams=5
                )
                
                # Obtener scores de confidence
                if hasattr(outputs, 'sequences_scores'):
                    confidence = torch.exp(outputs.sequences_scores[0]).item()
                    confidences.append(confidence)
        
        return {
            'text': ' '.join(texts),
            'confidence': np.mean(confidences) if confidences else 0.0
        }
    
    def _extract_with_paddle(self, image: np.ndarray) -> Dict:
        """Extracción con PaddleOCR"""
        result = self.paddle_ocr.ocr(image, cls=True)
        
        text_lines = []
        confidences = []
        
        for line in result[0]:
            text = line[1][0]
            confidence = line[1][1]
            text_lines.append(text)
            confidences.append(confidence)
        
        return {
            'text': ' '.join(text_lines),
            'confidence': np.mean(confidences) if confidences else 0.0
        }
    
    def _extract_with_cloud_vision(self, image_path: str) -> Dict:
        """Google Cloud Vision API - Excelente para handwriting"""
        url = f"https://vision.googleapis.com/v1/images:annotate?key={self.vision_api_key}"
        
        with open(image_path, 'rb') as image_file:
            content = image_file.read()
        
        requests_body = {
            'requests': [{
                'image': {
                    'content': content.decode('ISO-8859-1')
                },
                'features': [
                    {'type': 'DOCUMENT_TEXT_DETECTION'},
                    {'type': 'TEXT_DETECTION'}
                ],
                'imageContext': {
                    'languageHints': ['es', 'en']
                }
            }]
        }
        
        response = requests.post(url, json=requests_body)
        result = response.json()
        
        if 'responses' in result:
            full_text = result['responses'][0].get('fullTextAnnotation', {})
            text = full_text.get('text', '')
            
            # Calcular confidence promedio
            pages = full_text.get('pages', [])
            confidences = []
            for page in pages:
                for block in page.get('blocks', []):
                    confidences.append(block.get('confidence', 0))
            
            return {
                'text': text,
                'confidence': np.mean(confidences) if confidences else 0.0
            }
        
        return {'text': '', 'confidence': 0.0}
    
    def _extract_with_textract(self, image_path: str) -> Dict:
        """AWS Textract - Especializado en documentos médicos"""
        with open(image_path, 'rb') as document:
            response = self.textract_client.analyze_document(
                Document={'Bytes': document.read()},
                FeatureTypes=['TABLES', 'FORMS', 'SIGNATURES']
            )
        
        text_lines = []
        forms = []
        tables = []
        confidences = []
        
        for block in response['Blocks']:
            if block['BlockType'] == 'LINE':
                text_lines.append(block['Text'])
                confidences.append(block['Confidence'])
            elif block['BlockType'] == 'KEY_VALUE_SET':
                forms.append(block)
            elif block['BlockType'] == 'TABLE':
                tables.append(block)
        
        return {
            'text': ' '.join(text_lines),
            'confidence': np.mean(confidences) if confidences else 0.0,
            'forms': forms,
            'tables': tables
        }
    
    def _build_consensus(self, results: List[Dict]) -> str:
        """
        Construye texto consensuado usando votación y alineamiento
        """
        from difflib import SequenceMatcher
        
        # Filtrar por confidence mínima
        valid_results = [r for r in results if r['confidence'] > 0.5]
        
        if not valid_results:
            return results[0]['text'] if results else ''
        
        # Usar el resultado con mayor confidence como base
        base_result = max(valid_results, key=lambda x: x['confidence'])
        base_text = base_result['text']
        
        # Mejorar con otros resultados
        for result in valid_results:
            if result != base_result:
                # Alinear y mejorar texto
                matcher = SequenceMatcher(None, base_text, result['text'])
                
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == 'replace':
                        # Si el reemplazo tiene mejor contexto médico, usarlo
                        replacement = result['text'][j1:j2]
                        if self._is_medical_term(replacement):
                            base_text = base_text[:i1] + replacement + base_text[i2:]
        
        return base_text
    
    def _medical_spell_correction(self, text: str) -> str:
        """
        Corrección ortográfica con diccionario médico especializado
        """
        # Cargar diccionario médico
        medical_terms = self._load_medical_dictionary()
        
        # Usar SymSpell para corrección rápida
        from symspellpy import SymSpell, Verbosity
        
        sym_spell = SymSpell(max_dictionary_edit_distance=2)
        
        # Cargar diccionario médico
        for term in medical_terms:
            sym_spell.create_dictionary_entry(term, 1)
        
        # Corregir texto
        corrected_parts = []
        for word in text.split():
            suggestions = sym_spell.lookup(
                word, 
                Verbosity.CLOSEST,
                max_edit_distance=2
            )
            
            if suggestions:
                corrected_parts.append(suggestions[0].term)
            else:
                corrected_parts.append(word)
        
        return ' '.join(corrected_parts)
    
    def _load_medical_dictionary(self) -> List[str]:
        """Carga diccionario médico especializado"""
        medical_terms = []
        
        # Medicamentos comunes
        medications = [
            'aspirina', 'paracetamol', 'ibuprofeno', 'omeprazol', 
            'metformina', 'atorvastatina', 'losartan', 'enalapril',
            'amoxicilina', 'azitromicina', 'ciprofloxacino', 'metronidazol',
            'prednisona', 'dexametasona', 'hidrocortisona', 'betametasona',
            'furosemida', 'espironolactona', 'hidroclorotiazida', 'amlodipino',
            'propranolol', 'atenolol', 'carvedilol', 'metoprolol'
        ]
        
        # Términos médicos comunes
        medical_vocab = [
            'hipertensión', 'diabetes', 'dislipidemia', 'obesidad',
            'cefalea', 'migraña', 'vértigo', 'síncope',
            'disnea', 'taquicardia', 'bradicardia', 'arritmia',
            'hemograma', 'glucosa', 'creatinina', 'transaminasas',
            'radiografía', 'tomografía', 'resonancia', 'ecografía',
            'diagnóstico', 'pronóstico', 'tratamiento', 'evolución'
        ]
        
        # Abreviaturas médicas
        abbreviations = [
            'hta', 'dm', 'epoc', 'icc', 'iam', 'ave', 'tep',
            'rx', 'tac', 'rm', 'eco', 'ekg', 'ecg',
            'vo', 'im', 'iv', 'sc', 'bid', 'tid', 'qid',
            'mg', 'ml', 'mcg', 'ui', 'mmhg', 'lpm', 'rpm'
        ]
        
        medical_terms.extend(medications)
        medical_terms.extend(medical_vocab)
        medical_terms.extend(abbreviations)
        
        return medical_terms
    
    def _extract_medical_entities(self, text: str) -> List[Dict]:
        """
        Extrae entidades médicas específicas del texto
        """
        import medspacy
        
        # Cargar modelo médico en español
        nlp = medspacy.load("es_core_med7_lg")
        doc = nlp(text)
        
        entities = []
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char
            })
        
        return entities