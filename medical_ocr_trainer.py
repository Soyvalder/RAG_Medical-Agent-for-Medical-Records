import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
import cv2
import os
import json
from albumentations.pytorch import ToTensorV2
from custom_handwriting_model import MedicalHandwritingRecognizer

class MedicalHandwritingDataset(Dataset):
    """
    Dataset para entrenar con escritura médica real
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform or self.get_default_transform()
        
        # Cargar pares imagen-texto de historias clínicas anotadas
        self.samples = self._load_annotated_samples()
    
    def get_default_transform(self):
        """Augmentaciones para mejorar robustez"""
        return A.Compose([
            # Simular variaciones en calidad de escaneo
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50)),
                A.GaussianBlur(blur_limit=(3, 7)),
                A.MotionBlur(blur_limit=5)
            ], p=0.3),
            
            # Simular variaciones en iluminación
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
                A.RandomGamma(gamma_limit=(80, 120)),
                A.CLAHE(clip_limit=4.0)
            ], p=0.3),
            
            # Simular diferentes ángulos de escritura
            A.ShiftScaleRotate(
                shift_limit=0.1, 
                scale_limit=0.2, 
                rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                value=255
            ),
            
            # Simular manchas y artefactos
            A.OneOf([
                A.CoarseDropout(max_holes=3, max_height=20, max_width=20, fill_value=255),
                A.GridDistortion(distort_limit=0.3)
            ], p=0.2),
            
            # Normalización
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def _load_annotated_samples(self):
        """Carga muestras anotadas manualmente por médicos"""
        samples = []
        
        # Cargar desde diferentes fuentes
        sources = [
            'iam_handwriting_database',  # Base general
            'medical_prescriptions',      # Recetas médicas
            'clinical_notes',            # Notas clínicas
            'lab_reports_handwritten'    # Reportes de lab manuscritos
        ]
        
        for source in sources:
            source_path = os.path.join(self.data_dir, source)
            if os.path.exists(source_path):
                # Cargar anotaciones
                with open(f"{source_path}/annotations.json", 'r') as f:
                    annotations = json.load(f)
                
                for ann in annotations:
                    samples.append({
                        'image_path': os.path.join(source_path, ann['image']),
                        'text': ann['text'],
                        'metadata': ann.get('metadata', {})
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Cargar imagen
        image = cv2.imread(sample['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Aplicar transformaciones
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Tokenizar texto
        text = self.tokenize_medical_text(sample['text'])
        
        return {
            'image': image,
            'text': text,
            'metadata': sample['metadata']
        }
    
    def tokenize_medical_text(self, text):
        """Tokenización especializada para texto médico"""
        # Usar tokenizador médico especializado
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("PlanTL-GOB-ES/roberta-base-biomedical-clinical-es")
        
        tokens = tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        return tokens['input_ids'].squeeze()

def train_medical_ocr_model():
    """Script de entrenamiento completo"""
    # Configuración
    config = {
        'batch_size': 16,
        'learning_rate': 1e-4,
        'epochs': 100,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    # Dataset y DataLoader
    train_dataset = MedicalHandwritingDataset('./data/training')
    val_dataset = MedicalHandwritingDataset('./data/validation')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    # Modelo
    model = MedicalHandwritingRecognizer()
    
    # Training con PyTorch Lightning
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='./models/checkpoints',
        filename='medical-ocr-{epoch:02d}-{val_loss:.2f}',
        save_top_k=3,
        mode='min'
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        min_delta=0.00,
        patience=10,
        verbose=True,
        mode='min'
    )
    
    trainer = Trainer(
        max_epochs=config['epochs'],
        gpus=1 if config['device'] == 'cuda' else 0,
        callbacks=[checkpoint_callback, early_stop_callback],
        precision=16,  # Mixed precision training
        gradient_clip_val=1.0
    )
    
    trainer.fit(model, train_loader, val_loader)