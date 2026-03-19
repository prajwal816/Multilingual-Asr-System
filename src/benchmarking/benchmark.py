import time
import json
import yaml
import torch
from src.data.dataset_loader import ASRDatasetManager
from src.data.preprocess import add_noise
from src.evaluation.metrics import compute_metrics
from src.models.whisper_ft import WhisperFineTuner
from src.models.wav2vec2_baseline import Wav2Vec2Baseline

class BenchmarkHarness:
    """Evaluates ASR models under varying noise conditions."""
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)["benchmark"]
            
        self.dataset_manager = ASRDatasetManager({"dataset_name": self.config["datasets"][0]})
        self.dataset = self.dataset_manager.get_dataset()["test"]
        
    def _get_model(self, model_uri: str):
        if "whisper" in model_uri.lower():
            return WhisperFineTuner(model_uri, self.config["device"])
        else:
            return Wav2Vec2Baseline(model_uri, self.config["device"])
            
    def evaluate(self):
        results = {}
        
        for model_uri in self.config["models_to_evaluate"]:
            print(f"Benchmarking model: {model_uri}")
            model_wrapper = self._get_model(model_uri)
            results[model_uri] = {}
            
            for snr in self.config["noise_levels_snr_db"]:
                print(f"  Testing at SNR {snr} dB")
                preds = []
                refs = []
                latencies = []
                
                for sample in self.dataset:
                    # Import librosa here to load test sample
                    import librosa
                    audio_array, _ = librosa.load(sample["path"], sr=16000)
                    
                    # Add noise
                    if snr < 100: # Using 100 as effectively "no noise" internally if needed
                        audio_array = add_noise(audio_array, snr)
                        
                    # Measure inference latency
                    start_time = time.time()
                    transcription = model_wrapper.transcribe(audio_array)
                    latency = time.time() - start_time
                    
                    preds.append(transcription)
                    refs.append(sample["text"])
                    latencies.append(latency)
                    
                metrics = compute_metrics(preds, refs)
                avg_latency = sum(latencies) / len(latencies)
                
                results[model_uri][f"snr_{snr}"] = {
                    "wer": metrics["wer"],
                    "cer": metrics["cer"],
                    "avg_latency_s": avg_latency
                }
                
        # Save results
        with open(self.config["output_file"], "w") as f:
            json.dump(results, f, indent=4)
        
        print("Benchmarking completed and saved to", self.config["output_file"])
        return results
