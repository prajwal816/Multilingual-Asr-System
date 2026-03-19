import os
import random
import numpy as np
import soundfile as sf
from typing import List, Dict, Any
from datasets import Dataset, DatasetDict

def generate_dummy_multilingual_dataset(
    output_dir: str, 
    num_samples: int = 100, 
    languages: List[str] = ["en", "es", "fr"],
    duration_s: float = 3.0,
    sr: int = 16000
) -> DatasetDict:
    """
    Generates dummy audio files and transcripts to simulate a multilingual ASR dataset.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Dummy transcripts per language
    transcripts = {
        "en": ["hello world", "how are you today", "artificial intelligence is the future", "speech recognition test"],
        "es": ["hola mundo", "como estas hoy", "la inteligencia artificial es el futuro", "prueba de reconocimiento de voz"],
        "fr": ["bonjour le monde", "comment allez vous", "l'intelligence artificielle est l'avenir", "test de reconnaissance vocale"]
    }
    
    data = {"path": [], "text": [], "language": []}
    
    for i in range(num_samples):
        lang = random.choice(languages)
        text = random.choice(transcripts[lang])
        
        # Generate dummy white noise audio as placeholder
        audio = np.random.randn(int(duration_s * sr)).astype(np.float32) * 0.1
        
        # Add a simple sine wave to make it non-empty acoustic
        freq = random.uniform(200, 800)
        t = np.linspace(0, duration_s, int(duration_s * sr))
        audio += 0.5 * np.sin(2 * np.pi * freq * t)
        
        file_path = os.path.join(output_dir, f"sample_{i:04d}_{lang}.wav")
        sf.write(file_path, audio, sr)
        
        data["path"].append(file_path)
        data["text"].append(text)
        data["language"].append(lang)
        
    # Split into train/validation/test
    full_dataset = Dataset.from_dict(data)
    train_test = full_dataset.train_test_split(test_size=0.2, seed=42)
    test_eval = train_test['test'].train_test_split(test_size=0.5, seed=42)
    
    dataset_dict = DatasetDict({
        "train": train_test['train'],
        "validation": test_eval['train'],
        "test": test_eval['test']
    })
    
    return dataset_dict

class ASRDatasetManager:
    """Manages loading and preparing datasets for ASR."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_name = config.get("dataset_name", "dummy_multilingual")
        self.languages = config.get("language_codes", ["en"])
        
    def get_dataset(self) -> DatasetDict:
        if self.dataset_name == "dummy_multilingual":
            print(f"Generating dummy multilingual dataset for languages: {self.languages}")
            return generate_dummy_multilingual_dataset(
                output_dir="data/dummy_audio",
                num_samples=200,
                languages=self.languages
            )
        else:
            # Here we would load from HuggingFace datasets e.g., Common Voice
            # dataset = load_dataset(self.dataset_name, self.languages[0])
            raise NotImplementedError(f"Dataset {self.dataset_name} wrapper not implemented yet.")
