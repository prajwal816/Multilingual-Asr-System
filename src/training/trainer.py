import yaml
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from src.evaluation.metrics import compute_metrics
from typing import Dict, Any

class ASRTrainer:
    """Config-driven ASR trainer."""
    def __init__(self, config_path: str, model_wrapper, dataset):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.model_wrapper = model_wrapper
        self.dataset = dataset
        self.tokenizer = self.model_wrapper.processor.tokenizer
        self.processor = self.model_wrapper.processor
        self.model = self.model_wrapper.model
        
    def get_training_args(self) -> Seq2SeqTrainingArguments:
        tc = self.config["training"]
        
        args = Seq2SeqTrainingArguments(
            output_dir=tc["output_dir"],
            per_device_train_batch_size=tc.get("per_device_train_batch_size", 8),
            gradient_accumulation_steps=tc.get("gradient_accumulation_steps", 2),
            learning_rate=float(tc.get("learning_rate", 1e-4)),
            num_train_epochs=tc.get("num_train_epochs", 3),
            fp16=tc.get("fp16", True),
            evaluation_strategy="steps",
            eval_steps=tc.get("eval_steps", 50),
            save_strategy="steps",
            save_steps=tc.get("save_steps", 50),
            logging_steps=tc.get("logging_steps", 10),
            predict_with_generate=True,
            generation_max_length=225,
            seed=tc.get("seed", 42),
            report_to="none" # Switch to MLflow/WandB in production
        )
        return args
        
    def _compute_metrics(self, pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # replace -100 with the pad_token_id
        label_ids[label_ids == -100] = self.tokenizer.pad_token_id

        # generate predictions
        pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        # generate references
        label_str = self.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        return compute_metrics(pred_str, label_str)

    def train(self):
        """Execute the training pipeline."""
        training_args = self.get_training_args()
        
        # Prepare datasets using the model wrapper's map function
        print("Preparing datasets for model...")
        train_dataset = self.dataset["train"].map(
            self.model_wrapper.prepare_dataset, 
            remove_columns=self.dataset["train"].column_names
        )
        eval_dataset = self.dataset["validation"].map(
            self.model_wrapper.prepare_dataset, 
            remove_columns=self.dataset["validation"].column_names
        )
        
        import evaluate
        
        trainer = Seq2SeqTrainer(
            args=training_args,
            model=self.model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=None, # In a real scenario, use DataCollatorSpeechSeq2SeqWithPadding
            compute_metrics=self._compute_metrics,
            tokenizer=self.processor.feature_extractor,
        )
        
        print("Starting training...")
        trainer.train()
        print("Training completed. Saving final model.")
        trainer.save_model(training_args.output_dir)
