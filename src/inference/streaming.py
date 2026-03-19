import time
import numpy as np
import librosa
import torch

class StreamingASRSimulator:
    """Simulates real-time chunk-based streaming inference."""
    def __init__(self, model_wrapper, chunk_size_s: float = 1.0, overlap_s: float = 0.2):
        self.model = model_wrapper
        self.chunk_size_s = chunk_size_s
        self.overlap_s = overlap_s
        self.sr = 16000
        
        self.chunk_size_samples = int(self.chunk_size_s * self.sr)
        self.overlap_samples = int(self.overlap_s * self.sr)
        
    def stream_file(self, audio_path: str):
        """Simulates streaming an audio file chunk by chunk."""
        # Load the whole file
        audio, _ = librosa.load(audio_path, sr=self.sr)
        
        total_samples = len(audio)
        current_pos = 0
        
        print(f"Starting stream for {audio_path}")
        print("Transcript: ", end="", flush=True)
        
        while current_pos < total_samples:
            # Extract chunk
            end_pos = min(current_pos + self.chunk_size_samples, total_samples)
            chunk = audio[current_pos:end_pos]
            
            # Simulate real-time wait
            chunk_duration = len(chunk) / self.sr
            time.sleep(chunk_duration * 0.5) # x0.5 for faster simulation demo
            
            # Transcribe (in a real system we'd use constrained decoding/VAD)
            if len(chunk) > self.overlap_samples:
                transcription = self.model.transcribe(chunk)
                
                # Rudimentary approach to print stream updates
                print(f"[{transcription}] ", end="", flush=True)
                
            current_pos += (self.chunk_size_samples - self.overlap_samples)
            
        print("\nStream finished.")
