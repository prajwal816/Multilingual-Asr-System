import torch
import librosa
from transformers import AutoProcessor, AutoModelForCTC
from typing import Dict, Any

class Wav2Vec2Baseline:
    """Wav2Vec 2.0 baseline for evaluation."""
    def __init__(self, model_name: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForCTC.from_pretrained(model_name).to(self.device)
        
    def prepare_dataset(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Convert audio and labels to model format."""
        
        # Load audio
        audio_path = batch["path"]
        audio_array, _ = librosa.load(audio_path, sr=16000)
        
        # Audio inputs
        batch["input_values"] = self.processor(
            audio_array, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_values[0]
        
        # Because wav2vec2 is CTC, it uses tokenizer directly for labels
        with self.processor.as_target_processor():
            batch["labels"] = self.processor(batch["text"]).input_ids
            
        return batch

    def transcribe(self, audio_array) -> str:
        """Transcribe a single numpy audio array."""
        inputs = self.processor(
            audio_array, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_values.to(self.device)
        
        with torch.no_grad():
            logits = self.model(inputs).logits
            
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]
        return transcription
