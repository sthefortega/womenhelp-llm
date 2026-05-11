#!/usr/bin/env python3
"""
womenhelp_qlora.py — Fine-tuning QLoRA de Qwen2.5-7B para WomenHelp-MX Subtask 1
Clasificación de grado de violencia: 0=Mild, 1=Medium, 2=High, 3=Severe

Uso:
    python3 womenhelp_qlora.py --epochs 3
    python3 womenhelp_qlora.py --epochs 3 --use-gpu
"""

import os
import re
import sys
import json
import time
import zipfile
import logging
import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # sin display
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ─── ARGPARSE ─────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='WomenHelp QLoRA fine-tuning')
    p.add_argument('--epochs',      type=int,   default=3,
                   help='Número de epochs (default: 3)')
    p.add_argument('--batch-size',  type=int,   default=4,
                   help='Batch size por GPU (default: 4)')
    p.add_argument('--grad-accum',  type=int,   default=4,
                   help='Gradient accumulation steps (default: 4)')
    p.add_argument('--lr',          type=float, default=2e-4,
                   help='Learning rate (default: 2e-4)')
    p.add_argument('--max-len',     type=int,   default=768,
                   help='Max sequence length (default: 768)')
    p.add_argument('--lora-r',      type=int,   default=16,
                   help='LoRA rank (default: 16)')
    p.add_argument('--use-gpu',     action='store_true',
                   help='Forzar uso de GPU (falla si no hay)')
    p.add_argument('--model-path',  type=str,
                   default='/lustre/home/kgalvan/womenhelp/Qwen2.5-7B-Instruct-bnb-4bit',
                   help='Ruta local al modelo')
    p.add_argument('--data-dir',    type=str,
                   default='/lustre/home/kgalvan/womenhelp/subtask1',
                   help='Directorio con train.csv, devel.csv, test.csv')
    p.add_argument('--results-dir', type=str,
                   default='/lustre/home/kgalvan/womenhelp/resultados',
                   help='Directorio raíz de resultados')
    return p.parse_args()


# ─── DIRECTORIO DE RESULTADOS ─────────────────────────────────────────────────
def setup_run_dir(results_root: str, script_name: str) -> Path:
    """
    Crea resultados/<script_name>_r1, r2, r3... según el run.
    """
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)

    run_num = 1
    while (root / f'{script_name}_r{run_num}').exists():
        run_num += 1

    run_dir = root / f'{script_name}_r{run_num}'
    run_dir.mkdir(parents=True)
    (run_dir / 'plots').mkdir()
    (run_dir / 'submission').mkdir()
    (run_dir / 'checkpoints').mkdir()
    return run_dir


# ─── LOGGING ──────────────────────────────────────────────────────────────────
def setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger('womenhelp')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')

    # Consola
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Archivo
    fh = logging.FileHandler(run_dir / 'training.log')
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ─── LABELS ───────────────────────────────────────────────────────────────────
ID2LABEL = {0: 'Mild', 1: 'Medium', 2: 'High', 3: 'Severe'}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

SYSTEM_PROMPT = """Eres un sistema experto en clasificación de reportes de violencia de género en México.
Tu tarea es analizar el reporte y determinar el grado de violencia según la siguiente escala:

0 = Leve (Mild): Violencia psicológica o económica leve, sin agresión física directa.
1 = Medio (Medium): Violencia psicológica intensa, amenazas directas o agresión física menor.
2 = Alto (High): Agresión física evidente, violencia sexual o situación de alto riesgo para la víctima.
3 = Severo (Severe): Riesgo de vida inminente, violencia extrema, tentativa de feminicidio o delitos graves.

Responde ÚNICAMENTE con el número (0, 1, 2 o 3). Sin explicaciones."""


def make_prompt(text: str, label: int = None) -> str:
    user_msg = f"Reporte de violencia:\n{str(text).strip()}"
    if label is not None:
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{label}<|im_end|>"
        )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ─── PLOTS ────────────────────────────────────────────────────────────────────
def plot_loss(history: list, run_dir: Path):
    steps  = [h['step'] for h in history if 'loss' in h]
    losses = [h['loss'] for h in history if 'loss' in h]
    if not steps:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, losses, color='steelblue', linewidth=1.5)
    ax.set_title('Train Loss por paso')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / 'plots' / 'train_loss.png', dpi=150)
    plt.close()


def plot_macro_f1(f1_history: list, run_dir: Path):
    if not f1_history:
        return
    epochs = [h['epoch'] for h in f1_history]
    f1s    = [h['macro_f1'] for h in f1_history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, f1s, marker='o', color='darkorange', linewidth=2)
    ax.set_title('Macro-F1 en Devel por Epoch')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Macro-F1')
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / 'plots' / 'macro_f1.png', dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, macro_f1: float, run_dir: Path):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
        xticklabels=['Mild','Medium','High','Severe'],
        yticklabels=['Mild','Medium','High','Severe']
    )
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_title(f'Matriz de Confusión — Devel\nMacro-F1 = {macro_f1:.4f}')
    plt.tight_layout()
    plt.savefig(run_dir / 'plots' / 'confusion_matrix.png', dpi=150)
    plt.close()


def plot_distributions(y_true, y_pred, run_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    names = ['Mild', 'Medium', 'High', 'Severe']
    pd.Series(y_true).value_counts().sort_index().rename(index=ID2LABEL).plot(
        kind='bar', ax=ax1, color='steelblue')
    ax1.set_title('Distribución Real (Devel)')
    ax1.set_xticklabels(names, rotation=0)
    pd.Series(y_pred).value_counts().sort_index().rename(index=ID2LABEL).plot(
        kind='bar', ax=ax2, color='darkorange')
    ax2.set_title('Distribución Predicha (Devel)')
    ax2.set_xticklabels(names, rotation=0)
    plt.tight_layout()
    plt.savefig(run_dir / 'plots' / 'distributions.png', dpi=150)
    plt.close()


# ─── SUBMISSION ───────────────────────────────────────────────────────────────
def generate_submission(y_pred: np.ndarray, run_dir: Path, logger: logging.Logger):
    csv_path = run_dir / 'submission' / 'subtask1.csv'
    pd.Series(y_pred).to_csv(csv_path, index=False, header=False)

    # Verificar
    check = pd.read_csv(csv_path, header=None)
    assert check[0].isin([0,1,2,3]).all(), 'ERROR: valores fuera de rango'
    logger.info(f'subtask1.csv generado: {len(check)} filas ✅')

    zip_path = run_dir / 'submission' / 'predictions.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname='subtask1.csv')
    logger.info(f'predictions.zip listo: {zip_path}')
    return zip_path


# ─── INFERENCIA ───────────────────────────────────────────────────────────────
def predict_labels(model, tokenizer, df: pd.DataFrame,
                   label_token_ids: dict, device: str,
                   batch_size: int, max_len: int,
                   logger: logging.Logger) -> np.ndarray:
    import torch
    from transformers import AutoModelForCausalLM

    model.eval()
    inv_token_map = {v: k for k, v in label_token_ids.items()}
    preds  = []
    texts  = df['TEXT'].fillna('').tolist()
    prompts = [make_prompt(t) for t in texts]

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        enc = tokenizer(
            batch,
            return_tensors = 'pt',
            padding        = True,
            truncation     = True,
            max_length     = max_len,
        ).to(device)

        with torch.no_grad():
            outputs     = model(**enc)
            last_logits = outputs.logits[:, -1, :]

            # Restringir a solo los 4 tokens válidos
            mask = torch.full(last_logits.shape, float('-inf'), device=device)
            for label_id, tok_id in label_token_ids.items():
                mask[:, tok_id] = last_logits[:, tok_id]

            pred_tok_ids = mask.argmax(dim=-1).cpu().tolist()

        for tid in pred_tok_ids:
            preds.append(inv_token_map.get(tid, 2))

        done = min(i + batch_size, len(prompts))
        if done % 500 == 0 or done == len(prompts):
            logger.info(f'  Inferencia: {done}/{len(prompts)}')

    return np.array(preds)


# ─── CALLBACK ─────────────────────────────────────────────────────────────────
class MacroF1Callback:
    def __init__(self, eval_df, label_token_ids, device,
                 max_len, run_dir, logger):
        self.eval_df         = eval_df
        self.label_token_ids = label_token_ids
        self.device          = device
        self.max_len         = max_len
        self.run_dir         = run_dir
        self.logger          = logger
        self.best_f1         = 0.0
        self.history         = []

    def evaluate(self, model, tokenizer, epoch: int):
        from sklearn.metrics import f1_score, classification_report

        self.logger.info(f'📊 Evaluando devel — Epoch {epoch}')
        y_pred = predict_labels(
            model, tokenizer, self.eval_df,
            self.label_token_ids, self.device,
            batch_size=32, max_len=self.max_len,
            logger=self.logger
        )
        y_true    = self.eval_df['label'].values
        macro_f1  = f1_score(y_true, y_pred, average='macro')

        self.history.append({'epoch': epoch, 'macro_f1': macro_f1})
        self.logger.info('\n' + classification_report(
            y_true, y_pred,
            target_names=['Mild','Medium','High','Severe'],
            digits=4
        ))
        self.logger.info(f'Macro-F1: {macro_f1:.4f}  (mejor: {self.best_f1:.4f})')

        if macro_f1 > self.best_f1:
            self.best_f1 = macro_f1
            best_path = self.run_dir / 'checkpoints' / 'best_adapter'
            model.save_pretrained(str(best_path))
            tokenizer.save_pretrained(str(best_path))
            self.logger.info(f'✅ Mejor modelo guardado → {best_path}')

        return y_pred, y_true, macro_f1


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()

    # ── Nombre del script para la carpeta de resultados
    script_name = Path(__file__).stem   # e.g. "womenhelp_qlora"

    # ── Directorio del run
    run_dir = setup_run_dir(args.results_dir, script_name)

    # ── Logger
    logger = setup_logging(run_dir)
    logger.info('=' * 60)
    logger.info(f'WomenHelp QLoRA — Run: {run_dir.name}')
    logger.info(f'Inicio: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    logger.info('=' * 60)

    # ── Guardar config
    config = vars(args)
    config['run_dir'] = str(run_dir)
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # ─────────────────────────────────────────────────────────────────────
    # 1. DEVICE
    # ─────────────────────────────────────────────────────────────────────
    import torch

    if torch.cuda.is_available():
        device = 'cuda'
        logger.info(f'GPU detectada: {torch.cuda.get_device_name(0)}')
        logger.info(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
        use_4bit = True
    else:
        if args.use_gpu:
            logger.error('--use-gpu especificado pero no hay GPU disponible. Abortando.')
            sys.exit(1)
        device = 'cpu'
        use_4bit = False
        logger.warning('⚠️  GPU no disponible — corriendo en CPU (más lento)')

    logger.info(f'Device: {device}  |  4-bit: {use_4bit}')

    # ─────────────────────────────────────────────────────────────────────
    # 2. DATOS
    # ─────────────────────────────────────────────────────────────────────
    logger.info('Cargando datos...')
    data_dir = Path(args.data_dir)

    train_df = pd.read_csv(data_dir / 'train.csv').rename(columns={'CLASS': 'label'})
    devel_df = pd.read_csv(data_dir / 'devel.csv').rename(columns={'CLASS': 'label'})
    test_df  = pd.read_csv(data_dir / 'test.csv', header=None, names=['TEXT'])

    logger.info(f'Train: {len(train_df):,}  |  Devel: {len(devel_df):,}  |  Test: {len(test_df):,}')
    logger.info('Distribución train:')
    for i, name in ID2LABEL.items():
        n = (train_df['label'] == i).sum()
        logger.info(f'  {i} ({name:8s}): {n:5d}  ({n/len(train_df)*100:.1f}%)')

    # ─────────────────────────────────────────────────────────────────────
    # 3. MODELO Y TOKENIZADOR
    # ─────────────────────────────────────────────────────────────────────
    logger.info(f'Cargando modelo desde: {args.model_path}')

    from transformers import (
        AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
        TrainingArguments, DataCollatorForSeq2Seq, TrainerCallback
    )
    from peft import get_peft_model, LoraConfig, TaskType, PeftModel
    from trl import SFTTrainer
    from datasets import Dataset
    from sklearn.utils.class_weight import compute_class_weight

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Cargar modelo (4-bit si hay GPU, full si CPU)
    if device == 'cuda':
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype       = torch.float16,
            device_map        = 'auto',
            trust_remote_code = True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype       = torch.float32,
            device_map        = 'cpu',
            trust_remote_code = True,
        )

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f'Modelo cargado: {total_params/1e9:.2f}B parámetros')

    # ─────────────────────────────────────────────────────────────────────
    # 4. LORA
    # ─────────────────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r              = args.lora_r,
        lora_alpha     = args.lora_r * 2,
        lora_dropout   = 0.05,
        bias           = 'none',
        task_type      = TaskType.CAUSAL_LM,
        target_modules = ['q_proj','k_proj','v_proj','o_proj',
                          'gate_proj','up_proj','down_proj'],
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'LoRA: {trainable/1e6:.1f}M parámetros entrenables '
                f'({100*trainable/total_params:.2f}% del total)')

    # ─────────────────────────────────────────────────────────────────────
    # 5. TOKEN IDs DE LAS ETIQUETAS
    # ─────────────────────────────────────────────────────────────────────
    label_token_ids = {
        i: tokenizer.encode(str(i), add_special_tokens=False)[0]
        for i in range(4)
    }
    logger.info('Token IDs de etiquetas:')
    for i, tid in label_token_ids.items():
        logger.info(f'  "{i}" → token_id={tid}')

    # ─────────────────────────────────────────────────────────────────────
    # 6. DATASET HuggingFace
    # ─────────────────────────────────────────────────────────────────────
    def df_to_dataset(df):
        records = []
        for _, row in df.iterrows():
            records.append({
                'text': make_prompt(row['TEXT'], int(row['label']))
            })
        ds = Dataset.from_list(records)
        ds = ds.map(
            lambda b: tokenizer(
                b['text'],
                truncation = True,
                max_length = args.max_len,
                padding    = False,
            ),
            batched=True,
            remove_columns=['text']
        )
        ds = ds.map(lambda x: {'labels': x['input_ids']})
        return ds

    logger.info('Preparando dataset de entrenamiento...')
    train_dataset = df_to_dataset(train_df)
    logger.info(f'Dataset listo: {len(train_dataset):,} ejemplos')

    # ─────────────────────────────────────────────────────────────────────
    # 7. CALLBACK DE EVALUACIÓN
    # ─────────────────────────────────────────────────────────────────────
    callback_obj = MacroF1Callback(
        eval_df         = devel_df,
        label_token_ids = label_token_ids,
        device          = device,
        max_len         = args.max_len,
        run_dir         = run_dir,
        logger          = logger,
    )

    class HFMacroF1Callback(TrainerCallback):
        def on_epoch_end(self, trainer_args, state, control, model=None, tokenizer=None, **kwargs):
            epoch = int(state.epoch)
            callback_obj.evaluate(model, tokenizer, epoch)
            return control

    # ─────────────────────────────────────────────────────────────────────
    # 8. TRAINING ARGS
    # ─────────────────────────────────────────────────────────────────────
    steps_per_epoch = len(train_dataset) // (args.batch_size * args.grad_accum)
    total_steps     = steps_per_epoch * args.epochs
    warmup_steps    = int(total_steps * 0.05)

    logger.info(f'Steps/epoch: {steps_per_epoch}  |  Total: {total_steps}  |  Warmup: {warmup_steps}')

    training_args = TrainingArguments(
        output_dir                  = str(run_dir / 'checkpoints'),
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        gradient_accumulation_steps = args.grad_accum,
        learning_rate               = args.lr,
        warmup_steps                = warmup_steps,
        weight_decay                = 0.01,
        lr_scheduler_type           = 'cosine',
        fp16                        = (device == 'cuda') and (not torch.cuda.is_bf16_supported()),
        bf16                        = (device == 'cuda') and torch.cuda.is_bf16_supported(),
        logging_steps               = 20,
        save_strategy               = 'epoch',
        eval_strategy               = 'no',
        optim                       = 'adamw_torch',
        gradient_checkpointing      = (device == 'cuda'),
        report_to                   = 'none',
        seed                        = 42,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer          = tokenizer,
        model              = model,
        padding            = True,
        pad_to_multiple_of = 8,
        return_tensors     = 'pt',
    )

    # ─────────────────────────────────────────────────────────────────────
    # 9. TRAINER
    # ─────────────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model             = model,
        tokenizer         = tokenizer,
        train_dataset     = train_dataset,
        args              = training_args,
        data_collator     = data_collator,
        callbacks         = [HFMacroF1Callback()],
    )

    # ─────────────────────────────────────────────────────────────────────
    # 10. ENTRENAMIENTO
    # ─────────────────────────────────────────────────────────────────────
    logger.info('🚀 Iniciando entrenamiento...')
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    logger.info(f'✅ Entrenamiento completo en {elapsed/3600:.2f}h')
    logger.info(f'   Train Loss final: {train_result.training_loss:.4f}')
    logger.info(f'   Mejor Macro-F1 devel: {callback_obj.best_f1:.4f}')

    # ─────────────────────────────────────────────────────────────────────
    # 11. PLOTS
    # ─────────────────────────────────────────────────────────────────────
    logger.info('Generando plots...')
    plot_loss(trainer.state.log_history, run_dir)
    plot_macro_f1(callback_obj.history, run_dir)

    # ─────────────────────────────────────────────────────────────────────
    # 12. EVALUACIÓN FINAL EN DEVEL (con mejor modelo)
    # ─────────────────────────────────────────────────────────────────────
    logger.info('Cargando mejor adaptador para evaluación final...')
    best_path = run_dir / 'checkpoints' / 'best_adapter'
    if best_path.exists():
        model.load_adapter(str(best_path))

    y_pred_devel, y_true_devel, macro_f1_final = callback_obj.evaluate(
        model, tokenizer, epoch=-1
    )
    plot_confusion_matrix(y_true_devel, y_pred_devel, macro_f1_final, run_dir)
    plot_distributions(y_true_devel, y_pred_devel, run_dir)

    # ─────────────────────────────────────────────────────────────────────
    # 13. INFERENCIA EN TEST Y SUBMISSION
    # ─────────────────────────────────────────────────────────────────────
    logger.info(f'Generando predicciones para test ({len(test_df):,} registros)...')
    y_pred_test = predict_labels(
        model, tokenizer, test_df,
        label_token_ids, device,
        batch_size=32, max_len=args.max_len,
        logger=logger
    )

    logger.info('Distribución predicciones test:')
    for i, name in ID2LABEL.items():
        n = (y_pred_test == i).sum()
        logger.info(f'  {i} ({name:8s}): {n:5d}  ({n/len(y_pred_test)*100:.1f}%)')

    zip_path = generate_submission(y_pred_test, run_dir, logger)

    # ─────────────────────────────────────────────────────────────────────
    # 14. RESUMEN FINAL
    # ─────────────────────────────────────────────────────────────────────
    summary = {
        'run_dir'        : str(run_dir),
        'best_macro_f1'  : round(callback_obj.best_f1, 6),
        'final_macro_f1' : round(macro_f1_final, 6),
        'train_loss'     : round(train_result.training_loss, 6),
        'elapsed_hours'  : round(elapsed / 3600, 2),
        'f1_history'     : callback_obj.history,
    }
    with open(run_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info('=' * 60)
    logger.info('RESUMEN FINAL')
    logger.info(f'  Run dir      : {run_dir}')
    logger.info(f'  Macro-F1     : {macro_f1_final:.4f}')
    logger.info(f'  Submission   : {zip_path}')
    logger.info(f'  Tiempo total : {elapsed/3600:.2f}h')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()