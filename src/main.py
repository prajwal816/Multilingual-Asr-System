import argparse
import yaml
from pprint import pprint

from src.data.dataset_loader import ASRDatasetManager
from src.training.trainer import ASRTrainer
from src.evaluation.metrics import compute_metrics
from src.benchmarking.benchmark import BenchmarkHarness
from src.inference.streaming import StreamingASRSimulator
from src.models.whisper_ft import WhisperFineTuner
from src.models.wav2vec2_baseline import Wav2Vec2Baseline

def setup_cli():
    parser = argparse.ArgumentParser(description="Multilingual ASR System Pipeline")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train/Fine-tune an ASR model")
    train_parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    
    # Benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run noisy audio benchmark harness")
    bench_parser.add_argument("--config", type=str, default="configs/benchmark.yaml", help="Path to benchmark config")
    
    # Stream command
    stream_parser = subparsers.add_parser("stream", help="Simulate real-time chunk-based streaming")
    stream_parser.add_argument("--file", type=str, required=True, help="Path to audio file")
    stream_parser.add_argument("--model", type=str, default="openai/whisper-tiny", help="Model name or path")
    stream_parser.add_argument("--chunk_size_s", type=float, default=1.0, help="Chunk size in seconds")

    return parser.parse_args()

def main():
    args = setup_cli()
    
    if args.command == "train":
        print(f"Loading configuration from {args.config}...")
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            
        dataset_manager = ASRDatasetManager(config["data"])
        dataset = dataset_manager.get_dataset()
        
        if config["model"]["type"] == "whisper":
            model_wrapper = WhisperFineTuner(config["model"]["name"])
        else:
            model_wrapper = Wav2Vec2Baseline(config["model"]["name"])
            
        trainer = ASRTrainer(args.config, model_wrapper, dataset)
        trainer.train()
        
    elif args.command == "benchmark":
        print("Starting Benchmark Harness...")
        harness = BenchmarkHarness(args.config)
        results = harness.evaluate()
        pprint(results)
        
    elif args.command == "stream":
        print(f"Initializing Streaming ASR simulator with {args.model}...")
        if "whisper" in args.model.lower():
            model_wrapper = WhisperFineTuner(args.model)
        else:
            model_wrapper = Wav2Vec2Baseline(args.model)
            
        simulator = StreamingASRSimulator(model_wrapper, chunk_size_s=args.chunk_size_s)
        simulator.stream_file(args.file)
        
    else:
        print("Please provide a valid command: train, benchmark, stream")

if __name__ == "__main__":
    main()
