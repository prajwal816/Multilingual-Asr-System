import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from typing import Dict, Any, Optional

class WhisperFineTuner:
    """Wrapper for loading, processing, and generating with Whisper models."""
    def __init__(self, model_name: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.model.config.forced_decoder_ids = None
        self.model.config.suppress_tokens = []
        
    def prepare_dataset(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Convert audio and labels to model format."""
        
        # We need to load the audio if it's currently a path
        audio_path = batch["path"]
        audio_array, _ = librosa.load(audio_path, sr=16000)
        
        # Audio inputs
        batch["input_features"] = self.processor(
            audio_array, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features[0]
        
        # Labels
        batch["labels"] = self.processor.tokenizer(batch["text"]).input_ids
        return batch

    def transcribe(self, audio_array) -> str:
        """Transcribe a single numpy audio array."""
        inputs = self.processor(
            audio_array,
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features.to(self.device)
        
        with torch.no_grad():
            predicted_ids = self.model.generate(inputs)
            
        transcription = self.processor.batch_decode(
            predicted_ids, 
            skip_special_tokens=True
        )[0]
        return transcription
