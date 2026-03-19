import evaluate
import numpy as np
from typing import Dict, List, Tuple

# We load the normal evaluate metric for WER
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

def compute_metrics(pred_str: List[str], label_str: List[str]) -> Dict[str, float]:
    """Computes Word Error Rate (WER) and Character Error Rate (CER)."""
    wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
    cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
    
    return {"wer": wer, "cer": cer}

def compute_metrics_by_language(
    pred_str: List[str], 
    label_str: List[str], 
    languages: List[str]
) -> Dict[str, float]:
    """Computes WER broken down by language."""
    lang_to_preds = {}
    lang_to_labels = {}
    
    for p, l, lang in zip(pred_str, label_str, languages):
        if lang not in lang_to_preds:
            lang_to_preds[lang] = []
            lang_to_labels[lang] = []
            
        lang_to_preds[lang].append(p)
        lang_to_labels[lang].append(l)
        
    results = {}
    
    # Global metrics
    global_wer = wer_metric.compute(predictions=pred_str, references=label_str)
    results["global_wer"] = 100 * global_wer
    
    # Per-language metrics
    for lang in lang_to_preds:
        lang_wer = wer_metric.compute(
            predictions=lang_to_preds[lang], 
            references=lang_to_labels[lang]
        )
        results[f"wer_{lang}"] = 100 * lang_wer
        
    return results
